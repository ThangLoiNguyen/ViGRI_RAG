"""Paired validation ablation of the original and enriched GRI candidate prompts.

Uses the exact same deterministic validation sample and candidate builder for both
variants. Responses are stored only in temporary isolated cache directories so every
measured call is a real Ollama inference rather than a cache hit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vigri.common import F_VALIDATION, OUT, read_jsonl
from vigri.evaluate_llm import evaluate, stratified_sample
from vigri.label_excel import (ENV_DECISION_THRESHOLD, filter_blocks, prepare_blocks,
                               prepare_knowledge, build_block_prompt)
from vigri.llm import DEFAULT_MODEL, check_ollama


def exact_disclosure(row):
    return bool(row["truth_labels"]) and set(row["truth_labels"]) == set(row["predicted_labels"])


def broad_validation_sample(records, n_disclosure=36, n_env=8, n_negative=8):
    """Select a stable, label-balanced validation sample with company diversity."""
    positives = [row for row in records if row["labels"]]
    supports = Counter(code for row in positives for code in row["labels"])
    targets = {code: min(2, count) for code, count in supports.items()}
    selected, selected_ids, selected_docs, selected_companies = [], set(), set(), set()
    counts = Counter()
    for _ in range(min(n_disclosure, len(positives))):
        pool = [row for row in positives if row["sample_id"] not in selected_ids
                and row["document_id"] not in selected_docs]
        novel_company = [row for row in pool if row.get("company_id") not in selected_companies]
        if novel_company:
            pool = novel_company
        if not pool:
            pool = [row for row in positives if row["sample_id"] not in selected_ids]
        if not pool:
            break

        def score(row):
            gain = sum(1.0 / (1 + counts[code]) for code in set(row["labels"])
                       if counts[code] < targets[code])
            remaining_gain = sum(1.0 / (1 + counts[code]) for code in set(row["labels"]))
            tie = hashlib.sha1(row["sample_id"].encode("utf-8")).hexdigest()
            return gain, remaining_gain, -len(row["target_text"]), tie

        best = max(pool, key=score)
        selected.append(best)
        selected_ids.add(best["sample_id"])
        selected_docs.add(best["document_id"])
        if best.get("company_id"):
            selected_companies.add(best["company_id"])
        counts.update(set(best["labels"]))

    def add_controls(pool, limit):
        companies = set(selected_companies)
        docs = set(selected_docs)
        rows = sorted(pool, key=lambda row: hashlib.sha1(row["sample_id"].encode("utf-8")).hexdigest())
        added = 0
        for row in rows:
            if row["sample_id"] in selected_ids or row["document_id"] in docs:
                continue
            company = row.get("company_id")
            if company and company in companies:
                continue
            selected.append(row); selected_ids.add(row["sample_id"]); docs.add(row["document_id"])
            if company:
                companies.add(company)
            added += 1
            if added == limit:
                return
        # Relax company diversity only if the requested control count was unavailable.
        if added < limit:
            for row in rows:
                # If every report from a company is already represented, still add
                # the control from that report instead of silently shrinking the set.
                if row["sample_id"] in selected_ids:
                    continue
                selected.append(row); selected_ids.add(row["sample_id"]); docs.add(row["document_id"])
                added += 1
                if added == limit:
                    return

    add_controls([row for row in records if row["is_environmental"] and not row["labels"]], n_env)
    add_controls([row for row in records if not row["is_environmental"]], n_negative)
    return selected


def _prompt_hashes(rows, know):
    blocks = [{**row, "_prev": row.get("previous_text", "")} for row in rows]
    kept = filter_blocks(blocks, know, ENV_DECISION_THRESHOLD)
    prepared = prepare_blocks(kept, know)
    result = {}
    for block in kept:
        row = prepared[block["sample_id"]]
        # Deterministic guards bypass the LLM and therefore receive no candidates.
        if block.get("_forced_level"):
            result[block["sample_id"]] = {
                "candidate_codes": [], "execution_path": "deterministic_guard"}
            continue
        # Use the exact capped/ordered candidate list supplied to label_block.
        # Comparing raw retrieval order here caused a false mismatch even when
        # the candidate *set* given to each prompt was identical.
        from vigri.label_excel import block_candidates
        candidates = block_candidates([row["_cands"]])
        for variant in ("legacy", "enriched"):
            prompt = build_block_prompt(block, candidates, know["kb"], block.get("_prev", ""),
                                        block.get("_next", ""), prompt_variant=variant)
            result.setdefault(block["sample_id"], {"candidate_codes": candidates})[
                f"{variant}_prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "reports" / "prompt_paired_validation_2026-12-16.json")
    parser.add_argument("--per-standard", type=int, default=1)
    parser.add_argument("--n-env", type=int, default=2)
    parser.add_argument("--n-negative", type=int, default=2)
    parser.add_argument("--protocol", choices=("broad", "pilot"), default="broad",
                        help="broad=36 disclosure + 8 ENV + 8 NONE; pilot=small stratified sample")
    args = parser.parse_args()

    error = check_ollama(args.model)
    if error:
        raise SystemExit(error)
    validation = read_jsonl(F_VALIDATION)
    rows = (broad_validation_sample(validation) if args.protocol == "broad" else
            stratified_sample(validation, args.per_standard, args.n_env, args.n_negative))
    know = prepare_knowledge(cache_dir=OUT / "cache_eval")
    frozen_inputs = _prompt_hashes(rows, know)

    # Temporary folders guarantee the paired metrics and latency exclude disk-cache hits.
    # Keep each arm's raw result as a recoverable artifact in case a later
    # validation/reporting step fails. Isolated caches still guarantee cold calls.
    run_cache_root = args.out.parent / (args.out.stem + "_cache")
    legacy = evaluate(rows, know, args.model, ENV_DECISION_THRESHOLD,
                      prompt_variant="legacy", cache_dir=run_cache_root / "legacy")
    (args.out.parent / (args.out.stem + "_legacy_raw.json")).write_text(
        json.dumps(legacy, ensure_ascii=False, indent=2), encoding="utf-8")
    enriched = evaluate(rows, know, args.model, ENV_DECISION_THRESHOLD,
                        prompt_variant="enriched", cache_dir=run_cache_root / "enriched")
    (args.out.parent / (args.out.stem + "_enriched_raw.json")).write_text(
        json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")

    legacy_by_id = {row["sample_id"]: row for row in legacy["details"]}
    enriched_by_id = {row["sample_id"]: row for row in enriched["details"]}
    if set(legacy_by_id) != set(enriched_by_id) or set(legacy_by_id) != {r["sample_id"] for r in rows}:
        raise RuntimeError("Paired run không giữ nguyên validation sample IDs")
    for sample_id in legacy_by_id:
        candidates = frozen_inputs.get(sample_id, {}).get("candidate_codes", [])
        if (set(legacy_by_id[sample_id]["candidate_codes"])
                != set(enriched_by_id[sample_id]["candidate_codes"])
                or set(legacy_by_id[sample_id]["candidate_codes"]) != set(candidates)):
            raise RuntimeError(f"Candidate set thay đổi trong paired run: {sample_id}")

    comparable = [sample_id for sample_id in legacy_by_id if legacy_by_id[sample_id]["truth_labels"]]
    outcomes = []
    for sample_id in comparable:
        old, new = exact_disclosure(legacy_by_id[sample_id]), exact_disclosure(enriched_by_id[sample_id])
        outcomes.append({"sample_id": sample_id, "legacy_exact": old, "enriched_exact": new,
                         "paired_result": "enriched_win" if new and not old else
                         "legacy_win" if old and not new else "tie"})

    def latency_summary(result):
        calls = [row["latency_seconds"] for row in result["details"] if row["latency_seconds"] > 0]
        steady = calls[1:]  # first call includes any remaining model warm-up cost
        return {"uncached_calls": len(calls), "first_call_seconds": calls[0] if calls else None,
                "mean_seconds_all_calls": statistics.mean(calls) if calls else None,
                "median_seconds_all_calls": statistics.median(calls) if calls else None,
                "mean_seconds_excluding_first_call": statistics.mean(steady) if steady else None,
                "call_seconds": calls}

    payload = {
        "protocol": {
            "model": args.model, "split": "validation", "split_path": str(F_VALIDATION),
            "sample_strategy": ("deterministic rare-label-balanced sample with company diversity"
                                if args.protocol == "broad" else
                                "deterministic standard coverage plus ENV/NONE controls"),
            "protocol_name": args.protocol,
            "sample_size": len(rows), "sample_ids": [row["sample_id"] for row in rows],
            "same_candidates_asserted_for_all_ids": True,
            "prompt_variants": {
                "legacy": "prompt equivalent to checkout HEAD before topic path/reporting requirements/manual sibling contrasts",
                "enriched": "adds taxonomy topic in path, up to two reporting requirements per candidate, and curated sibling contrasts",
            },
            "temperature": 0,
            "cache": "isolated temporary directories; all measured calls uncached; removed after run",
            "run_order": "all legacy calls followed by all enriched calls; first-call latency reported separately",
            "thresholds_and_post_validation": "same runtime configuration for both arms",
            "candidate_hashes_and_prompt_hashes": frozen_inputs,
            "gold_support_by_code_in_sample": dict(Counter(
                code for row in rows for code in row["labels"])),
            "distinct_companies_in_sample": len({row.get("company_id") for row in rows if row.get("company_id")}),
            "control_counts": {
                "env_only": sum(bool(row["is_environmental"]) and not row["labels"] for row in rows),
                "none": sum(not row["is_environmental"] for row in rows)},
        },
        "legacy": {"metrics": {k: v for k, v in legacy.items() if k != "details"},
                   "latency": latency_summary(legacy)},
        "enriched": {"metrics": {k: v for k, v in enriched.items() if k != "details"},
                     "latency": latency_summary(enriched)},
        "paired_disclosure_exact_match": {
            "n_disclosure_blocks": len(comparable),
            "legacy_exact": sum(x["legacy_exact"] for x in outcomes),
            "enriched_exact": sum(x["enriched_exact"] for x in outcomes),
            "enriched_wins": sum(x["paired_result"] == "enriched_win" for x in outcomes),
            "legacy_wins": sum(x["paired_result"] == "legacy_win" for x in outcomes),
            "ties": sum(x["paired_result"] == "tie" for x in outcomes),
            "per_block": outcomes,
            "interpretation": "diagnostic pilot only; this sample is too small for a general quality claim",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"protocol": payload["protocol"],
                      "legacy_exact": payload["paired_disclosure_exact_match"]["legacy_exact"],
                      "enriched_exact": payload["paired_disclosure_exact_match"]["enriched_exact"],
                      "wins": {key: payload["paired_disclosure_exact_match"][key]
                               for key in ("enriched_wins", "legacy_wins", "ties")},
                      "latency": {"legacy": payload["legacy"]["latency"],
                                  "enriched": payload["enriched"]["latency"]}}, ensure_ascii=False, indent=2))
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()

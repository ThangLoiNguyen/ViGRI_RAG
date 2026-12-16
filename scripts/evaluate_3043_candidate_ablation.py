"""Paired end-to-end test of baseline-only vs fused candidates for GRI 304-3.

Uses all company-held-out test positives for 304-3 and all test blocks labeled
304-2 without 304-3 as same-family negative controls. Candidate arms differ only
in the candidate list; model, prompt, context, validation, and post-processing
are shared. This is a small diagnostic cohort, not a production estimate.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vigri.common import F_TEST, OUT, parse_evidence, read_jsonl
from vigri.evaluate import CANDIDATE_BASELINE_EXTRA, CANDIDATE_BASELINE_MIN_SCORE
from vigri.label_excel import (ENV_DECISION_THRESHOLD, block_candidates, filter_blocks,
                               label_block, prepare_blocks, prepare_knowledge)
from vigri.llm import DEFAULT_MODEL, check_ollama

TARGET = "GRI 304-3"
CONTROL = "GRI 304-2"


def select_rows(rows):
    positives = [r for r in rows if TARGET in r.get("labels", [])]
    controls = [r for r in rows if CONTROL in r.get("labels", [])
                and TARGET not in r.get("labels", [])]
    return positives + controls


def baseline_candidates(record):
    scored = sorted(((code, float(score)) for code, score in record.get("_scores", {}).items()
                     if float(score) >= CANDIDATE_BASELINE_MIN_SCORE),
                    key=lambda item: (-item[1], item[0]))[:CANDIDATE_BASELINE_EXTRA]
    return [{"gri_code": code, "source": "baseline", "baseline_score": round(score, 4)}
            for code, score in scored]


def codes(value):
    return [x for x in str(value or "").split("; ") if "-" in x]


def summarize(rows, arm):
    positives = [r for r in rows if TARGET in r["truth_labels"]]
    tp = sum(TARGET in r["predicted_labels"] for r in positives)
    fp = sum(TARGET in r["predicted_labels"] for r in rows if TARGET not in r["truth_labels"])
    fn = len(positives) - tp
    return {
        "records": len(rows),
        "target_support": len(positives),
        "candidate_recall_304_3": (sum(TARGET in r["candidate_codes"] for r in positives)
                                    / len(positives) if positives else None),
        "final_precision_304_3": tp / (tp + fp) if tp + fp else 0.0,
        "final_recall_304_3": tp / (tp + fn) if tp + fn else 0.0,
        "final_f1_304_3": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "review_required": sum(bool(r["needs_review"]) for r in rows),
        "uncached_calls": sum(int(r["structured_output_attempts"]) for r in rows),
        "latency_seconds": sum(float(r["latency_seconds"]) for r in rows),
        "arm": arm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "reports" / "llm_candidate_ablation_3043_improved_2026-12-16.json")
    args = parser.parse_args()
    error = check_ollama(args.model)
    if error:
        raise SystemExit(error)

    rows = select_rows(read_jsonl(F_TEST))
    positive_ids = {r["sample_id"] for r in rows if TARGET in r["labels"]}
    control_ids = {r["sample_id"] for r in rows if CONTROL in r["labels"] and TARGET not in r["labels"]}
    if not positive_ids or not control_ids:
        raise RuntimeError("Frozen test cohort requires 304-3 positives and 304-2-only controls")

    # Production knowledge is built from train + calibration; test blocks are excluded.
    know = prepare_knowledge(cache_dir=ROOT / "reports" / "cache_review")
    blocks = [{**r, "_prev": r.get("previous_text", ""), "_next": r.get("next_text", "")}
              for r in rows]
    kept = filter_blocks(blocks, know, ENV_DECISION_THRESHOLD)
    prepared = prepare_blocks(kept, know)
    output = {
        "protocol": {
            "model": args.model,
            "split": "company-held-out test",
            "split_path": str(F_TEST),
            "target_code": TARGET,
            "positive_sample_ids": sorted(positive_ids),
            "304_2_only_control_sample_ids": sorted(control_ids),
            "sample_ids": [r["sample_id"] for r in rows],
            "environment_gate_kept_ids": sorted(b["sample_id"] for b in kept),
            "baseline_candidate_min_score": CANDIDATE_BASELINE_MIN_SCORE,
            "baseline_candidate_max_extra": CANDIDATE_BASELINE_EXTRA,
            "fused_candidates_from_production_prepare_blocks": True,
            "prompt_variant": "legacy plus 304-3 evidence rule and expert adjudication negatives",
            "legacy_reference_artifact": "reports/llm_candidate_ablation_3043_2026-12-16.json",
            "temperature": 0,
            "cache_policy": "separate fresh arm directories; prompt/model cache cannot cross arms",
            "same_rows_and_candidate_policy_as_legacy_fused_reference": True,
            "same_rows_and_all_other_runtime_settings": True,
            "test_used_for_policy_tuning": False,
            "limitation": "small targeted cohort; not a corpus-wide or production estimate",
        },
        "arms": {},
        "paired": {},
        "complete": False,
    }

    legacy_path = ROOT / "reports" / "llm_candidate_ablation_3043_2026-12-16.json"
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    output["arms"] = {
        "baseline_only": legacy["arms"]["baseline_only"],
        "baseline_plus_retriever_legacy": legacy["arms"]["baseline_plus_retriever"],
    }

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_suffix(args.out.suffix + ".tmp")
        temp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(args.out)

    for arm in ("baseline_plus_retriever_improved",):
        details = []
        cache = args.out.parent / (args.out.stem + "_cache") / arm
        for index, block in enumerate(kept, 1):
            base = prepared[block["sample_id"]]
            current = copy.deepcopy(base)
            base_cands = baseline_candidates(base)
            fused_cands = copy.deepcopy(base.get("_cands", []))
            current["_cands"] = base_cands if arm == "baseline_only" else fused_cands
            candidates = block_candidates([current["_cands"]])
            start = time.time()
            pred = label_block(block, current, know, model=args.model, use_llm=True,
                               cache_dir=cache, include_debug=True, prompt_variant="legacy")
            elapsed = time.time() - start
            final_codes = codes(pred.get("gri_codes"))
            evidence_spans = parse_evidence(pred.get("evidence", ""))
            details.append({
                "sample_id": block["sample_id"],
                "truth_labels": block["labels"],
                "candidate_codes": candidates,
                "target_candidate_present": TARGET in candidates,
                "predicted_labels": final_codes,
                "target_final_predicted": TARGET in final_codes,
                "evidence": pred.get("evidence", ""),
                "evidence_contains_target_quote": all(
                    span in block["target_text"] for spans in evidence_spans.values() for span in spans),
                "needs_review": bool(pred.get("needs_review")),
                "review_codes": codes(pred.get("review_codes")),
                "rejected_codes": codes(pred.get("rejected_codes")),
                "source": pred.get("source"),
                "structured_output_attempts": pred.get("structured_output_attempts", 0),
                "structured_output_failures": pred.get("structured_output_failures", []),
                "latency_seconds": elapsed,
                "_raw_model_output": pred.get("_raw_model_output"),
            })
            output["arms"][arm] = {"details": details, "metrics": summarize(details, arm)}
            save()
            print(f"{arm} {index}/{len(kept)} {block['sample_id']} -> {pred.get('gri_codes','')} "
                  f"candidate_3043={TARGET in candidates}", flush=True)

    old = {r["sample_id"]: r for r in output["arms"]["baseline_only"]["details"]}
    legacy_fused = {r["sample_id"]: r for r in output["arms"]["baseline_plus_retriever_legacy"]["details"]}
    new = {r["sample_id"]: r for r in output["arms"]["baseline_plus_retriever_improved"]["details"]}
    if set(old) != set(new) or set(old) != {r["sample_id"] for r in kept}:
        raise RuntimeError("Paired arms do not contain identical test IDs")
    output["paired"] = {
        "target_code": TARGET,
        "legacy_fused_vs_improved_fused_same_candidates": {
            "same_candidate_lists": all(legacy_fused[s]["candidate_codes"] == new[s]["candidate_codes"] for s in new),
            "candidate_additions": sum(TARGET not in legacy_fused[s]["candidate_codes"]
                                        and TARGET in new[s]["candidate_codes"] for s in new),
            "final_target_wins": sum(not legacy_fused[s]["target_final_predicted"]
                                     and new[s]["target_final_predicted"] for s in new),
            "final_target_regressions": sum(legacy_fused[s]["target_final_predicted"]
                                            and not new[s]["target_final_predicted"] for s in new),
            "target_prediction_ties": sum(legacy_fused[s]["target_final_predicted"]
                                           == new[s]["target_final_predicted"] for s in new),
        },
        "candidate_additions": sum(TARGET not in old[s]["candidate_codes"]
                                    and TARGET in new[s]["candidate_codes"] for s in old),
        "final_target_wins": sum(not old[s]["target_final_predicted"]
                                 and new[s]["target_final_predicted"] for s in old),
        "final_target_regressions": sum(old[s]["target_final_predicted"]
                                        and not new[s]["target_final_predicted"] for s in old),
        "target_prediction_ties": sum(old[s]["target_final_predicted"]
                                      == new[s]["target_final_predicted"] for s in old),
        "all_ids": sorted(old),
    }
    output["complete"] = True
    save()
    print(json.dumps({"protocol": output["protocol"],
                      "baseline_only": output["arms"]["baseline_only"]["metrics"],
                      "baseline_plus_retriever_legacy": output["arms"]["baseline_plus_retriever_legacy"]["metrics"],
                      "baseline_plus_retriever_improved": output["arms"]["baseline_plus_retriever_improved"]["metrics"],
                      "paired": output["paired"]}, ensure_ascii=False, indent=2))
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()

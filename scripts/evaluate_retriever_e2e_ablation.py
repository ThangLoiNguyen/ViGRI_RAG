"""Paired validation ablation: baseline-only candidates vs current fused candidates.

Uses the frozen 52-ID validation cohort from the broad paired prompt report.
The existing fused arm cache is reused when its prompt/model/schema hashes match;
baseline-only calls use a separate cache namespace. No test records are loaded.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vigri.common import F_VALIDATION, OUT, ROOT, read_jsonl
from vigri.d5_classify import limit_candidates_by_standard
from vigri.label_excel import (
    BASELINE_CANDIDATE_MIN_SCORE,
    RETRIEVAL_POLICY,
    filter_blocks,
    prepare_blocks,
    prepare_knowledge,
)
from vigri.llm import DEFAULT_MODEL, check_ollama
import vigri.evaluate_llm as evaluator


def _candidate_maps(rows, know):
    blocks = [{**row, "_prev": row.get("previous_text", "")} for row in rows]
    kept = filter_blocks(blocks, know, evaluator.ENV_DECISION_THRESHOLD)
    prepared = prepare_blocks(kept, know)
    fused, baseline = {}, {}
    for sample_id, record in prepared.items():
        fused[sample_id] = record["_cands"]
        ranked = sorted(
            ((code, float(score)) for code, score in record["_scores"].items()
             if float(score) >= BASELINE_CANDIDATE_MIN_SCORE),
            key=lambda item: (-item[1], item[0]),
        )
        baseline_pool = [
            {"gri_code": code, "source": "baseline_only", "baseline_score": score}
            for code, score in ranked
        ]
        selected_codes = limit_candidates_by_standard([baseline_pool], RETRIEVAL_POLICY["max_candidates"])
        baseline[sample_id] = [item for code in selected_codes for item in baseline_pool
                               if item["gri_code"] == code]
    return fused, baseline


def _run_arm(rows, know, candidates, model, cache_dir):
    original_prepare = evaluator.prepare_blocks

    def prepared_with_arm(kept, knowledge, *args, **kwargs):
        prepared = original_prepare(kept, knowledge, *args, **kwargs)
        for sample_id, record in prepared.items():
            record["_cands"] = candidates.get(sample_id, [])
        return prepared

    evaluator.prepare_blocks = prepared_with_arm
    try:
        return evaluator.evaluate(rows, know, model, evaluator.ENV_DECISION_THRESHOLD,
                                  cache_dir=cache_dir)
    finally:
        evaluator.prepare_blocks = original_prepare


def _candidate_metrics(details):
    gold_n = hits = block_n = full_block_hits = 0
    per_code = {}
    sizes = []
    for row in details:
        truth = set(row["truth_labels"])
        candidate_set = set(row["candidate_codes"])
        sizes.append(len(candidate_set))
        if truth:
            block_n += 1
            full_block_hits += truth <= candidate_set
        gold_n += len(truth)
        hits += len(truth & candidate_set)
        for code in truth:
            stat = per_code.setdefault(code, {"support": 0, "candidate_hits": 0})
            stat["support"] += 1
            stat["candidate_hits"] += code in candidate_set
    for stat in per_code.values():
        stat["candidate_recall"] = stat["candidate_hits"] / stat["support"]
    return {
        "gold_code_candidate_recall": hits / gold_n if gold_n else 0.0,
        "all_gold_codes_present_block_rate": full_block_hits / block_n if block_n else 0.0,
        "disclosure_blocks": block_n,
        "gold_code_instances": gold_n,
        "mean_candidate_count_per_sample": sum(sizes) / max(len(sizes), 1),
        "per_code": per_code,
    }


def _paired_exact(arm_a, arm_b):
    a = {row["sample_id"]: (set(row["truth_labels"]) == set(row["predicted_labels"]))
         for row in arm_a["details"] if row["truth_labels"]}
    b = {row["sample_id"]: (set(row["truth_labels"]) == set(row["predicted_labels"]))
         for row in arm_b["details"] if row["truth_labels"]}
    common = sorted(a.keys() & b.keys())
    return {
        "disclosure_blocks": len(common),
        "baseline_only_exact_correct": sum(a[k] for k in common),
        "fused_exact_correct": sum(b[k] for k in common),
        "baseline_only_wins": sum(a[k] and not b[k] for k in common),
        "fused_wins": sum(b[k] and not a[k] for k in common),
        "ties": sum(a[k] == b[k] for k in common),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=str(ROOT / "reports" /
                                              "retriever_e2e_ablation_2026-12-17.json"))
    parser.add_argument("--cache-root", default=None,
                        help="isolated cache root; stores one subdirectory per candidate arm")
    args = parser.parse_args()
    error = check_ollama(args.model)
    if error:
        raise SystemExit(error)

    paired_path = ROOT / "reports" / "prompt_paired_validation_broad_2026-12-16.json"
    paired = json.loads(paired_path.read_text(encoding="utf-8"))
    sample_ids = paired["protocol"]["sample_ids"]
    all_rows = read_jsonl(F_VALIDATION)
    by_id = {row["sample_id"]: row for row in all_rows}
    missing = sorted(set(sample_ids) - by_id.keys())
    if missing:
        raise SystemExit(f"Frozen validation IDs missing: {missing[:5]}")
    rows = [by_id[sample_id] for sample_id in sample_ids]
    know = prepare_knowledge(cache_dir=OUT / "cache_eval")
    fused, baseline = _candidate_maps(rows, know)

    report = {
        "protocol": {
            "generated_at": "2026-12-17",
            "model": args.model,
            "split": "validation",
            "cohort": "reports/prompt_paired_validation_broad_2026-12-16.json",
            "sample_size": len(rows),
            "sample_ids": sample_ids,
            "candidate_policy_baseline_only": (
                f"classifier scores >= {BASELINE_CANDIDATE_MIN_SCORE}; top-ranked "
                f"up to {RETRIEVAL_POLICY['max_candidates']} with parent-standard diversity"),
            "candidate_policy_fused": "current hierarchical retriever + up to 3 baseline additions",
            "shared": "same IDs, model, prompt template, evidence gate, postprocessor, environment threshold",
            "cache_root": args.cache_root or "reports/retriever_e2e_ablation_2026-12-16_cache",
            "cache_policy": "cached responses are reused only on exact prompt/model/schema/runtime hash match",
            "knowledge_source": "train + calibration; validation used only for evaluation",
        },
        "arms": {},
    }

    cache_root = Path(args.cache_root) if args.cache_root else ROOT / "reports" / \
        "retriever_e2e_ablation_2026-12-16_cache"
    fused_cache = cache_root / "fused"
    baseline_cache = cache_root / "baseline_only"
    raw_results = {}
    for name, candidates, cache in (("baseline_only", baseline, baseline_cache),
                                    ("fused", fused, fused_cache)):
        result = _run_arm(rows, know, candidates, args.model, cache)
        raw_results[name] = result
        report["arms"][name] = {
            "candidate_metrics": _candidate_metrics(result["details"]),
            "pipeline_metrics": {key: value for key, value in result.items() if key != "details"},
            "details": result["details"],
        }
        print(f"Completed {name}: candidates="
              f"{report['arms'][name]['candidate_metrics']['gold_code_candidate_recall']:.3f}, "
              f"final_f1={result['multilabel']['micro_f1']:.3f}, "
              f"exact={result['multilabel']['exact_match_disclosure_blocks']:.3f}, "
              f"review={result['review_rate']:.3f}", flush=True)

    report["paired_exact_match"] = _paired_exact(raw_results["baseline_only"],
                                                 raw_results["fused"])
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {destination}")


if __name__ == "__main__":
    main()

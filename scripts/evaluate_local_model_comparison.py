"""Screen local LLMs on the same rare-label-balanced frozen validation blocks.

This is a model screen, not a production benchmark. The current Gemma result is
reused from the post-schema full-cohort run; challengers get isolated caches.
Candidates and all pipeline policy are held fixed to the fused retriever arm.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vigri.common import F_VALIDATION, OUT, read_jsonl, to_standard
from vigri.label_excel import prepare_knowledge
from vigri.llm import check_ollama
import vigri.evaluate_llm as evaluator
from evaluate_retriever_e2e_ablation import _candidate_maps


def choose_rare_label_blocks(rows, size):
    labeled = [row for row in rows if row["labels"]]
    support = Counter(code for row in labeled for code in set(row["labels"]))
    uncovered = set(support)
    picked = []
    company_counts = Counter()
    while uncovered and len(picked) < size:
        remaining = [row for row in labeled if row not in picked]
        if not remaining:
            break
        def score(row):
            codes = set(row["labels"])
            rare_gain = sum(1 / support[code] for code in codes & uncovered)
            company = row["document_id"].split("_")[0]
            diversity = 0.2 / (1 + company_counts[company])
            return (rare_gain + diversity, -len(row["target_text"]), row["sample_id"])
        best = max(remaining, key=score)
        picked.append(best)
        uncovered -= set(best["labels"])
        company_counts[best["document_id"].split("_")[0]] += 1
    return picked


def aggregate(details):
    tp = fp = fn = exact = block_n = review_tp = review_fp = review_n = review_blocks = 0
    gold = candidate_hits = 0
    latencies = []
    stage = Counter()
    for row in details:
        truth, pred = set(row["truth_labels"]), set(row["predicted_labels"])
        pending = set(row.get("review_codes", []))
        review_blocks += bool(row.get("needs_review"))
        candidates = set(row.get("candidate_codes", []))
        tp += len(truth & pred)
        fp += len(pred - truth)
        fn += len(truth - pred)
        review_n += len(pending)
        review_tp += len(pending & truth)
        review_fp += len(pending - truth)
        gold += len(truth)
        candidate_hits += len(truth & candidates)
        if truth:
            block_n += 1
            exact += truth == pred
        if row.get("latency_seconds"):
            latencies.append(row["latency_seconds"])
        stage.update(row.get("gold_code_stage_outcomes", {}).values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    forced_precision = (tp + review_tp) / (tp + fp + review_n) if tp + fp + review_n else 0.0
    forced_recall = (tp + review_tp) / (tp + fn) if tp + fn else 0.0
    forced_f1 = (2 * forced_precision * forced_recall / (forced_precision + forced_recall)
                 if forced_precision + forced_recall else 0.0)
    return {
        "disclosure_blocks": block_n, "gold_codes": gold,
        "candidate_recall": candidate_hits / gold if gold else 0.0,
        "micro_precision": precision, "micro_recall": recall,
        "micro_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "exact_match": exact / block_n if block_n else 0.0,
        "blocks_needing_review_rate": review_blocks / max(len(details), 1),
        "review_suggestions_per_disclosure_block": review_n / max(block_n, 1),
        "review_suggestions": review_n, "review_true_positives": review_tp,
        "review_false_positives": review_fp,
        "forced_accept_precision": forced_precision,
        "forced_accept_recall": forced_recall, "forced_accept_f1": forced_f1,
        "mean_latency_seconds": sum(latencies) / len(latencies) if latencies else None,
        "stage_outcomes": dict(stage),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen3:8b,qwen3.5:4b")
    parser.add_argument("--sample-size", type=int, default=12)
    parser.add_argument("--out", default=str(ROOT / "reports" / "local_model_screen_2026-12-17.json"))
    parser.add_argument("--cache-root", default=str(ROOT / "reports" / "local_model_screen_2026-12-17_cache"))
    parser.add_argument("--no-thinking", action="store_true",
                        help="Disable Ollama thinking for models whose /api/show metadata supports it")
    parser.add_argument("--timeout-seconds", type=float, default=180,
                        help="Per-request timeout for bounded challenger inference")
    args = parser.parse_args()

    broad = json.loads((ROOT / "reports" / "prompt_paired_validation_broad_2026-12-16.json")
                       .read_text(encoding="utf-8"))
    ids = set(broad["protocol"]["sample_ids"])
    all_rows = {row["sample_id"]: row for row in read_jsonl(F_VALIDATION)}
    rows = choose_rare_label_blocks([all_rows[sid] for sid in broad["protocol"]["sample_ids"]
                                    if all_rows[sid]["labels"]], args.sample_size)
    sample_ids = [row["sample_id"] for row in rows]
    know = prepare_knowledge(cache_dir=OUT / "cache_eval")
    fused, _ = _candidate_maps(rows, know)

    out = {
        "protocol": {
            "kind": "screening pilot; not a production-quality estimate",
            "cohort_source": "reports/prompt_paired_validation_broad_2026-12-16.json",
            "source_model_run": "reports/retriever_e2e_ablation_post_schema_2026-12-17.json",
            "split": "validation", "sample_size": len(rows), "sample_ids": sample_ids,
            "selection": "greedy rare-code coverage with company diversity",
            "fixed_candidate_policy": "current fused hierarchical retriever plus baseline additions",
            "fixed_pipeline": "same prompt, schema, evidence gate, postprocessor, and env threshold",
            "held_out_test_used": False,
            "runtime_profile": ({"think": False, "timeout_seconds": args.timeout_seconds}
                                if args.no_thinking else {"timeout_seconds": args.timeout_seconds}),
            "models": {},
        }
    }

    prior_path = ROOT / "reports" / "retriever_e2e_ablation_post_schema_2026-12-17.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_fused = {row["sample_id"]: row for row in prior["arms"]["fused"]["details"]}
    gemma_rows = [prior_fused[sid] for sid in sample_ids]
    out["protocol"]["models"]["gemma4:e2b"] = {"source": "existing full-cohort fresh-cache run",
                                               "metrics": aggregate(gemma_rows), "details": gemma_rows}

    original_prepare = evaluator.prepare_blocks
    def prepare_fixed(kept, knowledge, *args, **kwargs):
        prepared = original_prepare(kept, knowledge, *args, **kwargs)
        for sample_id, record in prepared.items():
            record["_cands"] = fused.get(sample_id, [])
        return prepared

    evaluator.prepare_blocks = prepare_fixed
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        destination.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    checkpoint()
    try:
        for model in [name.strip() for name in args.models.split(",") if name.strip()]:
            error = check_ollama(model)
            if error:
                raise SystemExit(error)
            print(f"Starting {model} on {len(rows)} frozen disclosure blocks", flush=True)
            runtime_config = {"timeout_seconds": args.timeout_seconds}
            if args.no_thinking:
                runtime_config["think"] = False
            result = evaluator.evaluate(rows, know, model, evaluator.ENV_DECISION_THRESHOLD,
                                        cache_dir=Path(args.cache_root) / model.replace(":", "_"),
                                        runtime_config=runtime_config)
            out["protocol"]["models"][model] = {"source": "fresh isolated cache",
                                                 "metrics": aggregate(result["details"]),
                                                 "details": result["details"]}
            print(f"Completed {model}: F1={out['protocol']['models'][model]['metrics']['micro_f1']:.3f}; "
                  f"EM={out['protocol']['models'][model]['metrics']['exact_match']:.3f}; "
                  f"latency={out['protocol']['models'][model]['metrics']['mean_latency_seconds']}", flush=True)
            checkpoint()
    finally:
        evaluator.prepare_blocks = original_prepare

    checkpoint()
    print(f"Report: {destination}")


if __name__ == "__main__":
    main()

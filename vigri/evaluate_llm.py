"""Smoke/evaluation runner cho full RAG + LLM trên company-held-out test.

Knowledge và baseline chỉ dùng train split. Sampling cố định phủ các nhánh GRI,
ENV và negative; response được cache nên có thể chạy tiếp sau khi gián đoạn.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import F_TEST, F_TRAIN, F_VALIDATION, OUT, ROOT, read_jsonl, to_standard
from vigri.label_excel import (ENV_DECISION_THRESHOLD, filter_blocks, label_block, prepare_blocks,
                               prepare_knowledge)
from vigri.llm import DEFAULT_MODEL, check_ollama, extract_json


def attribute_gold_code_outcome(code, candidates, raw_codes, final_codes, execution_path,
                                review_codes=(), rejected_codes=()):
    """Attribute a reference code to its actual pipeline disposition."""
    if code in final_codes:
        return "final_correct"
    if execution_path == "environment_filter":
        return "environment_gate_miss"
    if code not in candidates:
        return "retrieval_miss"
    if code in review_codes:
        return "review_pending"
    if code in rejected_codes:
        return "postprocessor_rejected"
    if execution_path != "llm_output":
        return "baseline_or_fallback_miss"
    if code not in raw_codes:
        return "llm_decision_miss"
    return "postprocessor_removed"


def _raw_disclosure_codes(prediction):
    debug = prediction.get("_raw_model_output") if prediction else None
    if not debug:
        return []
    try:
        raw_obj = extract_json(debug)
    except (ValueError, TypeError, AttributeError):
        return []
    if not isinstance(raw_obj, dict):
        return []
    values = raw_obj.get("gri_codes", [])
    values = [values] if isinstance(values, str) else values
    return list(dict.fromkeys(str(code) for code in values or [] if "-" in str(code)))


def stratified_sample(records, per_standard=1, n_env=4, n_negative=4):
    """Greedy deterministic: ưu tiên block phủ nhiều nhánh chưa có, sau đó ENV/negative."""
    labeled = sorted((r for r in records if r["labels"]), key=lambda r: (r["document_id"], r["sample_id"]))
    targets = sorted({to_standard(l) for r in labeled for l in r["labels"]})
    picked, counts = [], Counter()
    while any(counts[t] < per_standard for t in targets):
        candidates = [r for r in labeled if r not in picked]
        if not candidates:
            break
        def gain(r):
            branches = {to_standard(l) for l in r["labels"]}
            return (sum(counts[b] < per_standard for b in branches), len(r["labels"]), -len(r["target_text"]))
        best = max(candidates, key=gain)
        if gain(best)[0] == 0:
            break
        picked.append(best)
        for branch in {to_standard(l) for l in best["labels"]}:
            counts[branch] += 1
    env = [r for r in records if r["is_environmental"] and not r["labels"]][:n_env]
    neg = [r for r in records if not r["is_environmental"]][:n_negative]
    return picked + env + neg


def code_cover_sample(records, n_env=4, n_negative=4):
    """Deterministic greedy set cover for rare disclosure codes, plus ENV/NONE controls."""
    labeled = sorted((r for r in records if r["labels"]),
                     key=lambda r: (r["document_id"], r["sample_id"]))
    uncovered = {code for row in labeled for code in row["labels"]}
    picked = []
    while uncovered:
        candidates = [row for row in labeled if row not in picked]
        if not candidates:
            break
        best = max(candidates, key=lambda row: (
            len(uncovered & set(row["labels"])), len(row["labels"]), -len(row["target_text"])))
        gain = uncovered & set(best["labels"])
        if not gain:
            break
        picked.append(best)
        uncovered -= gain
    selected = list(picked)
    used = {row["sample_id"] for row in selected}
    for pool, limit in (([r for r in records if r["is_environmental"] and not r["labels"]], n_env),
                        ([r for r in records if not r["is_environmental"]], n_negative)):
        seen_docs = set()
        for row in pool:
            if row["sample_id"] in used or row["document_id"] in seen_docs:
                continue
            selected.append(row)
            used.add(row["sample_id"])
            seen_docs.add(row["document_id"])
            if len(seen_docs) >= limit:
                break
    return selected


def evaluate(rows, know, model, env_threshold, prompt_variant="legacy", cache_dir=None):
    # filter_blocks cần record theo cùng schema và sẽ gắn metadata tạm trực tiếp.
    blocks = [{**r, "_prev": r.get("previous_text", "")} for r in rows]
    kept = filter_blocks(blocks, know, env_threshold)
    prepared = prepare_blocks(kept, know)
    cache = Path(cache_dir) if cache_dir else OUT / "llm_eval" / model.replace(":", "_")
    predictions, latencies = {}, {}
    for i, b in enumerate(kept, 1):
        t0 = time.time()
        pred = label_block(b, prepared[b["sample_id"]], know, model=model, use_llm=True,
                           cache_dir=cache, include_debug=True, prompt_variant=prompt_variant)
        latencies[b["sample_id"]] = time.time() - t0
        predictions[b["sample_id"]] = pred
        print(f"{i}/{len(kept)} {b['sample_id']} -> {pred['label_level']} {pred['gri_codes']} "
              f"({latencies[b['sample_id']]:.1f}s)", flush=True)

    truth_env, pred_env, truth_labels, pred_labels, details = [], [], [], [], []
    for r in rows:
        pred = predictions.get(r["sample_id"])
        plevel = pred["label_level"] if pred else "NONE"
        pcodes = [c for c in (pred["gri_codes"].split("; ") if pred else []) if "-" in c]
        truth_env.append(bool(r["is_environmental"])); pred_env.append(plevel != "NONE")
        truth_labels.append(r["labels"]); pred_labels.append(pcodes)
        source = pred.get("source", "") if pred else "environment_filter"
        execution_path = ("llm_output" if source.startswith("llm") else
                          "deterministic_or_baseline" if pred else "environment_filter")
        candidate_codes = [c for c in (pred["candidates"].split("; ") if pred else []) if c]
        raw_codes = _raw_disclosure_codes(pred)
        review_codes = [c for c in (pred["review_codes"].split("; ") if pred else []) if "-" in c]
        rejected_codes = [c for c in (pred["rejected_codes"].split("; ") if pred else []) if "-" in c]
        code_outcomes = {code: attribute_gold_code_outcome(
            code, set(candidate_codes), set(raw_codes), set(pcodes), execution_path,
            set(review_codes), set(rejected_codes))
            for code in r["labels"]}
        details.append({"sample_id": r["sample_id"], "document_id": r["document_id"],
                        "truth_environmental": bool(r["is_environmental"]), "truth_labels": r["labels"],
                        "predicted_level": plevel, "predicted_labels": pcodes,
                        "candidate_codes": candidate_codes,
                        "raw_llm_codes": raw_codes,
                        "review_codes": review_codes,
                        "rejected_codes": rejected_codes,
                        "gold_code_stage_outcomes": code_outcomes,
                        "confidence": pred["confidence"] if pred else None,
                        "raw_confidence": pred.get("raw_confidence") if pred else None,
                        "confidence_method": pred.get("confidence_method") if pred else None,
                        "structured_output_attempts": pred.get("structured_output_attempts", 0) if pred else 0,
                        "structured_output_failures": pred.get("structured_output_failures", []) if pred else [],
                        "prediction_source": source, "execution_path": execution_path,
                        "needs_review": pred["needs_review"] if pred else False,
                        "review_reason": pred["review_reason"] if pred else "filtered_as_none",
                        "evidence": pred["evidence"] if pred else "", "latency_seconds": latencies.get(r["sample_id"], 0)})
    ep, er, ef, _ = precision_recall_fscore_support(truth_env, pred_env, average="binary", zero_division=0)
    classes = sorted({c for labels in truth_labels + pred_labels for c in labels})
    if classes:
        mlb = MultiLabelBinarizer(classes=classes)
        y = mlb.fit_transform(truth_labels); yp = mlb.transform(pred_labels)
        mp, mr, mf, _ = precision_recall_fscore_support(y, yp, average="micro", zero_division=0)
    else:
        mp = mr = mf = 0.0
    disclosure_idx = [i for i, labels in enumerate(truth_labels) if labels]
    disclosure_exact = (sum(set(truth_labels[i]) == set(pred_labels[i]) for i in disclosure_idx) /
                        len(disclosure_idx)) if disclosure_idx else 0.0
    candidate_hits = sum(set(truth_labels[i]).issubset(set(details[i]["candidate_codes"]))
                         for i in disclosure_idx)
    source_counts = Counter(d["execution_path"] for d in details)
    structured_attempts = sum(d["structured_output_attempts"] for d in details)
    structured_failures = sum(len(d["structured_output_failures"]) for d in details)
    structured_fallbacks = sum(d["prediction_source"] == "baseline" and
                               bool(d["structured_output_failures"]) for d in details)
    code_stats = {}
    for code in classes:
        tp = sum(code in truth_labels[i] and code in pred_labels[i] for i in range(len(rows)))
        fp = sum(code not in truth_labels[i] and code in pred_labels[i] for i in range(len(rows)))
        fn = sum(code in truth_labels[i] and code not in pred_labels[i] for i in range(len(rows)))
        p = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        code_stats[code] = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                            "precision": p, "recall": rec,
                            "f1": 2 * p * rec / (p + rec) if p + rec else 0.0}
    candidate_misses = [{"sample_id": rows[i]["sample_id"],
                         "missing_codes": sorted(set(truth_labels[i]) - set(details[i]["candidate_codes"]))}
                        for i in disclosure_idx
                        if not set(truth_labels[i]).issubset(set(details[i]["candidate_codes"]))]
    gate_false_negatives = [d["sample_id"] for d in details
                            if d["truth_labels"] and d["execution_path"] == "environment_filter"]
    stage_counts = Counter(outcome for row in details
                           for outcome in row["gold_code_stage_outcomes"].values())
    per_code_stage_counts = {}
    for row in details:
        for code, outcome in row["gold_code_stage_outcomes"].items():
            per_code_stage_counts.setdefault(code, Counter())[outcome] += 1
    macro_f1 = sum(v["f1"] for v in code_stats.values()) / max(len(code_stats), 1)
    raw_y, raw_pred = [], []
    for i in disclosure_idx:
        raw_codes = _raw_disclosure_codes(predictions.get(rows[i]["sample_id"]))
        raw_y.append(truth_labels[i])
        raw_pred.append(raw_codes)
    raw_tp = sum(len(set(a) & set(b)) for a, b in zip(raw_y, raw_pred))
    raw_fp = sum(len(set(b) - set(a)) for a, b in zip(raw_y, raw_pred))
    raw_fn = sum(len(set(a) - set(b)) for a, b in zip(raw_y, raw_pred))
    raw_p = raw_tp / (raw_tp + raw_fp) if raw_tp + raw_fp else 0.0
    raw_r = raw_tp / (raw_tp + raw_fn) if raw_tp + raw_fn else 0.0
    raw_exact = sum(set(a) == set(b) for a, b in zip(raw_y, raw_pred)) / max(len(raw_y), 1)
    return {"sample_size": len(rows), "blocks_after_environment_filter": len(kept),
            "prediction_path_counts": dict(source_counts),
            "structured_output": {
                "attempts": structured_attempts, "failures": structured_failures,
                "failure_rate_per_attempt": structured_failures / max(structured_attempts, 1),
                "blocks_falling_back_after_failure": structured_fallbacks,
            },
            "environment": {"precision": ep, "recall": er, "f1": ef},
            "multilabel": {"micro_precision": mp, "micro_recall": mr, "micro_f1": mf,
                           "macro_f1": macro_f1, "per_code": code_stats,
                           "exact_match": sum(a == b for a, b in zip(map(set, truth_labels), map(set, pred_labels))) / len(rows),
                           "exact_match_disclosure_blocks": disclosure_exact,
                           "candidate_contains_all_truth_disclosure_blocks":
                               candidate_hits / len(disclosure_idx) if disclosure_idx else 0.0,
                           "n_disclosure_blocks": len(disclosure_idx)},
            "raw_llm_disclosure": {"micro_precision": raw_p, "micro_recall": raw_r,
                                   "micro_f1": 2 * raw_p * raw_r / (raw_p + raw_r)
                                   if raw_p + raw_r else 0.0,
                                   "exact_match": raw_exact,
                                   "n_disclosure_blocks": len(disclosure_idx)},
            "stage_diagnostics": {
                "gold_blocks_filtered_before_llm": gate_false_negatives,
                "gold_codes_missing_from_candidates": candidate_misses,
                "gold_code_outcome_counts": dict(stage_counts),
                "per_code_gold_outcome_counts": {
                    code: dict(counts) for code, counts in sorted(per_code_stage_counts.items())},
                "outcome_legend": {
                    "environment_gate_miss": "gold label was filtered before candidate retrieval/LLM",
                    "retrieval_miss": "gold code was absent from the candidate set",
                    "llm_decision_miss": "candidate reached LLM but was absent from raw LLM codes",
                    "review_pending": "raw LLM selected the code and final pipeline retained it for human review",
                    "postprocessor_rejected": "raw LLM selected the code but a post-processing rule rejected it",
                    "postprocessor_removed": "raw LLM selected the code but it appears in neither final, review, nor rejected outputs",
                    "baseline_or_fallback_miss": "LLM output unavailable and fallback path missed the code",
                    "final_correct": "gold code appears in final disclosure output",
                }},
            "latency": {"total_seconds": sum(latencies.values()),
                        "mean_seconds_per_call": sum(latencies.values()) / max(len(latencies), 1)},
            "review_rate": sum(bool(d["needs_review"]) for d in details) / len(details), "details": details}


def main():
    ap = argparse.ArgumentParser(description="Đánh giá full RAG+LLM trên sample test không rò rỉ")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--per-standard", type=int, default=1)
    ap.add_argument("--n-env", type=int, default=4)
    ap.add_argument("--n-negative", type=int, default=4)
    ap.add_argument("--split", choices=("validation", "test"), default="validation",
                    help="development uses validation; test is for final frozen evaluation")
    ap.add_argument("--strategy", choices=("standard", "code-cover", "all-disclosure"),
                    default="code-cover")
    ap.add_argument("--env-threshold", type=float, default=ENV_DECISION_THRESHOLD)
    ap.add_argument("--out", default=str(ROOT / "reports" / "llm_smoke_report.json"))
    a = ap.parse_args()
    err = check_ollama(a.model)
    if err:
        raise SystemExit(err)
    split_path = F_VALIDATION if a.split == "validation" else F_TEST
    split_records = read_jsonl(split_path)
    if a.strategy == "standard":
        rows = stratified_sample(split_records, a.per_standard, a.n_env, a.n_negative)
    elif a.strategy == "all-disclosure":
        rows = [r for r in split_records if r["labels"]]
        rows.extend(code_cover_sample([r for r in split_records if not r["labels"]],
                                      a.n_env, a.n_negative))
    else:
        rows = code_cover_sample(split_records, a.n_env, a.n_negative)
    # Match production knowledge: train is augmented with calibration only after
    # calibration scores have been fit; validation and test remain excluded.
    know = prepare_knowledge(cache_dir=OUT / "cache_eval")
    report = {"protocol": {"model": a.model, "split": a.split, "split_path": str(split_path),
                            "knowledge_source": "train + calibration (production refit)",
                            "knowledge_pool_size": know["pool_size"],
                            "calibration_records": know["calibration_size"],
                            "sample_strategy": a.strategy,
                            "cache_policy": "prompt hash + model; latency là wall-time và có thể là cache hit",
                            "per_standard": a.per_standard, "n_env": a.n_env,
                            "n_negative": a.n_negative, "env_threshold": a.env_threshold},
              "result": evaluate(rows, know, a.model, a.env_threshold)}
    dst = Path(a.out); dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report["result"].items() if k != "details"}, ensure_ascii=False, indent=2))
    print("Report:", dst)


if __name__ == "__main__":
    main()

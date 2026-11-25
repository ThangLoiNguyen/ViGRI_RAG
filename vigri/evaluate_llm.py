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

from vigri.common import F_TEST, F_TRAIN, OUT, ROOT, read_jsonl, to_standard
from vigri.label_excel import (ENV_DECISION_THRESHOLD, filter_blocks, label_block, prepare_blocks,
                               prepare_knowledge)
from vigri.llm import DEFAULT_MODEL, check_ollama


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


def evaluate(rows, know, model, env_threshold):
    # filter_blocks cần record theo cùng schema và sẽ gắn metadata tạm trực tiếp.
    blocks = [{**r, "_prev": r.get("previous_text", "")} for r in rows]
    kept = filter_blocks(blocks, know, env_threshold)
    prepared = prepare_blocks(kept, know)
    cache = OUT / "llm_eval" / model.replace(":", "_")
    predictions, latencies = {}, {}
    for i, b in enumerate(kept, 1):
        t0 = time.time()
        pred = label_block(b, prepared[b["sample_id"]], know, model=model, use_llm=True, cache_dir=cache)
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
        details.append({"sample_id": r["sample_id"], "document_id": r["document_id"],
                        "truth_environmental": bool(r["is_environmental"]), "truth_labels": r["labels"],
                        "predicted_level": plevel, "predicted_labels": pcodes,
                        "candidate_codes": pred["candidates"].split("; ") if pred else [],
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
    return {"sample_size": len(rows), "blocks_after_environment_filter": len(kept),
            "prediction_path_counts": dict(source_counts),
            "structured_output": {
                "attempts": structured_attempts, "failures": structured_failures,
                "failure_rate_per_attempt": structured_failures / max(structured_attempts, 1),
                "blocks_falling_back_after_failure": structured_fallbacks,
            },
            "environment": {"precision": ep, "recall": er, "f1": ef},
            "multilabel": {"micro_precision": mp, "micro_recall": mr, "micro_f1": mf,
                           "exact_match": sum(a == b for a, b in zip(map(set, truth_labels), map(set, pred_labels))) / len(rows),
                           "exact_match_disclosure_blocks": disclosure_exact,
                           "candidate_contains_all_truth_disclosure_blocks":
                               candidate_hits / len(disclosure_idx) if disclosure_idx else 0.0,
                           "n_disclosure_blocks": len(disclosure_idx)},
            "latency": {"total_seconds": sum(latencies.values()),
                        "mean_seconds_per_call": sum(latencies.values()) / max(len(latencies), 1)},
            "review_rate": sum(bool(d["needs_review"]) for d in details) / len(details), "details": details}


def main():
    ap = argparse.ArgumentParser(description="Đánh giá full RAG+LLM trên sample test không rò rỉ")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--per-standard", type=int, default=1)
    ap.add_argument("--n-env", type=int, default=4)
    ap.add_argument("--n-negative", type=int, default=4)
    ap.add_argument("--env-threshold", type=float, default=ENV_DECISION_THRESHOLD)
    ap.add_argument("--out", default=str(ROOT / "reports" / "llm_smoke_report.json"))
    a = ap.parse_args()
    err = check_ollama(a.model)
    if err:
        raise SystemExit(err)
    test = read_jsonl(F_TEST)
    rows = stratified_sample(test, a.per_standard, a.n_env, a.n_negative)
    know = prepare_knowledge(cache_dir=OUT / "cache_eval", samples_path=F_TRAIN)
    report = {"protocol": {"model": a.model, "knowledge_source": str(F_TRAIN),
                            "sample_strategy": "branch-stratified + ENV + negative",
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

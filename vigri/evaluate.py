"""Đánh giá offline, không gọi LLM: filter, multi-label baseline và candidate RAG.

Threshold chỉ được chọn trên validation; test được chạy sau khi threshold đã khóa.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (fbeta_score, hamming_loss, jaccard_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score)
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import F_TEST, F_TRAIN, F_VALIDATION, ROOT, read_jsonl
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, predict_baseline
from vigri.d4_retrieve import retrieve
from vigri.d5_classify import fuse_candidates

CANDIDATE_BASELINE_MIN_SCORE = 0.05  # khóa sau grid search trên validation


def _binary_metrics(y, pred):
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1),
            "f2": float(fbeta_score(y, pred, beta=2, zero_division=0))}


def tune_env_threshold(y, probabilities):
    choices = [(float(t), fbeta_score(y, probabilities >= t, beta=2, zero_division=0))
               for t in np.arange(0.10, 0.91, 0.05)]
    return max(choices, key=lambda x: (x[1], -x[0]))[0]


def tune_label_threshold(y, probabilities):
    choices = [(float(t), fbeta_score(y.ravel(), (probabilities >= t).ravel(), beta=1, zero_division=0))
               for t in np.arange(0.10, 0.81, 0.05)]
    return max(choices, key=lambda x: (x[1], -x[0]))[0]


def multilabel_metrics(y, pred, classes):
    p, r, f1, support = precision_recall_fscore_support(y, pred, average=None, zero_division=0)
    labeled = np.any(y, axis=1)
    return {
        "micro_precision": float(precision_score(y, pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y, pred, average="micro", zero_division=0)),
        "micro_f1": float(fbeta_score(y, pred, beta=1, average="micro", zero_division=0)),
        "macro_f1": float(fbeta_score(y, pred, beta=1, average="macro", zero_division=0)),
        "macro_f1_supported": float(np.mean(f1[support > 0])) if np.any(support > 0) else 0.0,
        "exact_match": float(np.mean(np.all(y == pred, axis=1))),
        "exact_match_disclosure_blocks": float(np.mean(np.all(y[labeled] == pred[labeled], axis=1)))
        if np.any(labeled) else 0.0,
        "disclosure_blocks": int(np.sum(labeled)),
        "hamming_loss": float(hamming_loss(y, pred)),
        "samples_jaccard": float(jaccard_score(y, pred, average="samples", zero_division=0)),
        "per_label": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                           "support": int(support[i])} for i, c in enumerate(classes)},
    }


def candidate_metrics(records, cards, model, top_k=5):
    labeled = [r for r in records if r["labels"]]
    if not labeled:
        return {"records": 0, "retriever_label_recall": 0.0, "fused_label_recall": 0.0,
                "retriever_all_labels": 0.0, "fused_all_labels": 0.0}
    retr = retrieve(labeled, cards, top_k)
    _, probs = predict_baseline(model, labeled)
    hit_r = hit_f = total = all_r = all_f = 0
    per_label = {c: {"support": 0, "retriever_hits": 0, "fused_hits": 0} for c in model["classes"]}
    candidate_sizes = []
    for row, rr, pr in zip(labeled, retr, probs):
        truth = set(row["labels"])
        rcodes = {c["gri_code"] for c in rr["candidates"]}
        scores = {c: float(v) for c, v in zip(model["classes"], pr)}
        fcodes = {c["gri_code"] for c in fuse_candidates(
            rr["candidates"], scores, min_score=CANDIDATE_BASELINE_MIN_SCORE)[:7]}
        candidate_sizes.append(len(fcodes))
        hit_r += len(truth & rcodes); hit_f += len(truth & fcodes); total += len(truth)
        all_r += truth <= rcodes; all_f += truth <= fcodes
        for code in truth:
            stat = per_label.setdefault(code, {"support": 0, "retriever_hits": 0, "fused_hits": 0})
            stat["support"] += 1
            stat["retriever_hits"] += code in rcodes
            stat["fused_hits"] += code in fcodes
    for stat in per_label.values():
        n = stat["support"]
        stat["retriever_recall"] = stat["retriever_hits"] / n if n else None
        stat["fused_recall"] = stat["fused_hits"] / n if n else None
    return {"records": len(labeled), "retriever_k": top_k, "fused_max_candidates": 7,
            "mean_fused_candidates": float(np.mean(candidate_sizes)),
            "retriever_label_recall": hit_r / total,
            "fused_label_recall": hit_f / total, "retriever_all_labels": all_r / len(labeled),
            "fused_all_labels": all_f / len(labeled), "per_label": dict(sorted(per_label.items()))}


def evaluate(train, validation, test, standards):
    train_companies = {r["company_id"] for r in train}
    val_companies = {r["company_id"] for r in validation}
    test_companies = {r["company_id"] for r in test}
    overlap = {"train_validation": sorted(train_companies & val_companies),
               "train_test": sorted(train_companies & test_companies),
               "validation_test": sorted(val_companies & test_companies)}
    if any(overlap.values()):
        raise ValueError(f"Rò rỉ company giữa split: {overlap}")

    model = fit_baseline(train)
    classes = model["classes"]
    mlb = MultiLabelBinarizer(classes=classes)
    mlb.fit([classes])
    val_env_p, val_p = predict_baseline(model, validation)
    test_env_p, test_p = predict_baseline(model, test)
    val_env_y = np.asarray([bool(r["is_environmental"]) for r in validation])
    test_env_y = np.asarray([bool(r["is_environmental"]) for r in test])
    env_threshold = tune_env_threshold(val_env_y, val_env_p)

    # Đánh giá classifier disclosure riêng trên các block môi trường thật.
    val_idx = np.where(val_env_y)[0]
    test_idx = np.where(test_env_y)[0]
    val_y = mlb.transform([[l for l in validation[i]["labels"] if l in classes] for i in val_idx])
    test_y = mlb.transform([[l for l in test[i]["labels"] if l in classes] for i in test_idx])
    label_threshold = tune_label_threshold(val_y, val_p[val_idx])
    cards = build_cards(standards, train)

    report = {
        "protocol": {"training_records": len(train), "validation_records": len(validation),
                     "test_records": len(test), "group_overlap": overlap,
                     "thresholds_selected_on": "validation", "test_used_for_tuning": False,
                     "candidate_policy": {"retriever_k": 5, "max_candidates": 7,
                                          "baseline_min_score": CANDIDATE_BASELINE_MIN_SCORE,
                                          "selected_on": "validation"}},
        "thresholds": {"environmental": env_threshold, "disclosure": label_threshold},
        "validation": {
            "environment_filter": _binary_metrics(val_env_y, val_env_p >= env_threshold),
            "multilabel_on_true_environmental": multilabel_metrics(val_y, val_p[val_idx] >= label_threshold, classes),
            "candidate": candidate_metrics(validation, cards, model),
        },
        "test": {
            "environment_filter": _binary_metrics(test_env_y, test_env_p >= env_threshold),
            "multilabel_on_true_environmental": multilabel_metrics(test_y, test_p[test_idx] >= label_threshold, classes),
            "candidate": candidate_metrics(test, cards, model),
        },
        "model": {"classes": classes, "knowledge_cards": len(cards), **model["training_stats"],
                  "taxonomy_labels": len(standards),
                  "zero_shot_only_labels": sorted({s["gri_code"] for s in standards} - set(classes)),
                  "data_policy": "existing_data_only_no_synthetic_samples"},
    }
    return report


def main():
    ap = argparse.ArgumentParser(description="Đánh giá baseline + candidate trên split cố định")
    ap.add_argument("--out", default=str(ROOT / "reports" / "baseline_report.json"))
    a = ap.parse_args()
    standards = json.loads(Path("kb/gri_env_standards.json").read_text(encoding="utf-8"))
    report = evaluate(read_jsonl(F_TRAIN), read_jsonl(F_VALIDATION), read_jsonl(F_TEST), standards)
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"thresholds": report["thresholds"], "validation": report["validation"],
                      "test": report["test"]}, ensure_ascii=False, indent=2))
    print("Report:", dst)


if __name__ == "__main__":
    main()

"""Đánh giá offline, không gọi LLM: filter, multi-label baseline và candidate RAG.

Threshold chỉ được chọn trên validation; test được chạy sau khi threshold đã khóa.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (fbeta_score, hamming_loss, jaccard_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score, brier_score_loss)
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import (F_CALIBRATION, F_TEST, F_TRAIN, F_VALIDATION, ROOT, read_jsonl,
                          assert_no_external_holdout_records)
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, fit_calibration, predict_baseline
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


def tune_per_label_thresholds(y, probabilities, classes, global_threshold, min_support=20):
    """Threshold riêng từng mã với empirical-Bayes shrinkage về ngưỡng global.

    Validation support nhỏ làm threshold cực đoan và không tổng quát. Chỉ tune từ 20
    positive; ngưỡng tối ưu được co về global theo support/(support+30) và bị giới hạn
    trong ±0,20. Test tuyệt đối không tham gia phép tính này.
    """
    out = {}
    for j, code in enumerate(classes):
        support = int(y[:, j].sum())
        if support < min_support or support == len(y):
            out[code] = float(global_threshold)
            continue
        choices = [(float(t), fbeta_score(y[:, j], probabilities[:, j] >= t, beta=1, zero_division=0))
                   for t in np.arange(0.10, 0.91, 0.05)]
        best = max(choices, key=lambda x: (x[1], -abs(x[0] - global_threshold)))[0]
        reliability = support / (support + 30.0)
        shrunk = global_threshold + reliability * (best - global_threshold)
        out[code] = float(min(global_threshold + 0.20, max(global_threshold - 0.20, shrunk)))
    return out


def apply_label_thresholds(probabilities, classes, thresholds):
    return probabilities >= np.asarray([thresholds[c] for c in classes], dtype=float)


def calibration_metrics(y, probabilities, bins=10):
    """ECE/Brier cho score nhị phân; hỗ trợ vector hoặc ma trận multi-label."""
    truth = np.asarray(y, dtype=int).reshape(-1)
    prob = np.asarray(probabilities, dtype=float).reshape(-1)
    if not len(truth):
        return {"records": 0, "brier": None, "ece": None}
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    details = []
    for i in range(bins):
        mask = (prob >= edges[i]) & (prob < edges[i + 1] if i < bins - 1 else prob <= edges[i + 1])
        if not np.any(mask):
            continue
        confidence, accuracy, n = float(prob[mask].mean()), float(truth[mask].mean()), int(mask.sum())
        ece += n / len(truth) * abs(confidence - accuracy)
        details.append({"from": float(edges[i]), "to": float(edges[i + 1]), "n": n,
                        "mean_score": confidence, "empirical_accuracy": accuracy})
    return {"records": int(len(truth)), "brier": float(brier_score_loss(truth, prob)),
            "ece": float(ece), "bins": details}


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


def evaluate(train, validation, calibration, test, standards, baseline_options=None,
             refit_after_calibration=True):
    for split_name, split_rows in (("train", train), ("validation", validation),
                                   ("calibration", calibration), ("test", test)):
        assert_no_external_holdout_records(split_rows, split_name)
    company_sets = {name: {r["company_id"] for r in rows} for name, rows in
                    (("train", train), ("validation", validation), ("calibration", calibration), ("test", test))}
    overlap = {}
    names = list(company_sets)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap[f"{left}_{right}"] = sorted(company_sets[left] & company_sets[right])
    if any(overlap.values()):
        raise ValueError(f"Rò rỉ company giữa split: {overlap}")

    baseline_options = baseline_options or {}
    model = fit_baseline(train, **baseline_options)
    fit_calibration(model, calibration)  # predictions OOF: model này chưa từng học calibration companies
    if refit_after_calibration:
        fitted_calibration = model["calibration"]
        model = fit_baseline(train + calibration, **baseline_options)
        model["calibration"] = fitted_calibration
    classes = model["classes"]
    mlb = MultiLabelBinarizer(classes=classes)
    mlb.fit([classes])
    val_env_p, val_p = predict_baseline(model, validation)
    test_env_p, test_p = predict_baseline(model, test)
    val_env_p_calibrated, val_p_calibrated = predict_baseline(
        model, validation, calibrated=True, calibrate_labels=True)
    test_env_p_calibrated, test_p_calibrated = predict_baseline(
        model, test, calibrated=True, calibrate_labels=True)
    val_env_y = np.asarray([bool(r["is_environmental"]) for r in validation])
    test_env_y = np.asarray([bool(r["is_environmental"]) for r in test])
    env_threshold = tune_env_threshold(val_env_y, val_env_p)

    # Đánh giá classifier disclosure riêng trên các block môi trường thật.
    val_idx = np.where(val_env_y)[0]
    test_idx = np.where(test_env_y)[0]
    val_y = mlb.transform([[l for l in validation[i]["labels"] if l in classes] for i in val_idx])
    test_y = mlb.transform([[l for l in test[i]["labels"] if l in classes] for i in test_idx])
    label_threshold = tune_label_threshold(val_y, val_p[val_idx])
    label_thresholds = tune_per_label_thresholds(val_y, val_p[val_idx], classes, label_threshold)
    final_training = train + calibration if refit_after_calibration else train
    cards = build_cards(standards, final_training)

    report = {
        "protocol": {"training_base_records": len(train), "final_training_records": len(final_training),
                     "validation_records": len(validation),
                     "calibration_records": len(calibration), "test_records": len(test), "group_overlap": overlap,
                     "thresholds_selected_on": "validation", "calibration_fitted_on": "calibration",
                     "calibration_protocol": ("held_out_predictions_then_refit_classifier_on_train_plus_calibration"
                                              if refit_after_calibration else "strict_holdout_no_refit"),
                     "test_used_for_tuning": False,
                     "baseline_options": baseline_options,
                     "candidate_policy": {"retriever_k": 5, "max_candidates": 7,
                                          "baseline_min_score": CANDIDATE_BASELINE_MIN_SCORE,
                                          "selected_on": "validation"}},
        "thresholds": {"environmental": env_threshold, "disclosure_global": label_threshold,
                       "disclosure_per_label": label_thresholds},
        "calibration": {
            "environment_raw_validation": calibration_metrics(val_env_y, val_env_p),
            "environment_raw_test": calibration_metrics(test_env_y, test_env_p),
            "environment_shadow_validation": calibration_metrics(val_env_y, val_env_p_calibrated),
            "environment_shadow_test": calibration_metrics(test_env_y, test_env_p_calibrated),
            "disclosure_raw_validation": calibration_metrics(val_y, val_p[val_idx]),
            "disclosure_raw_test": calibration_metrics(test_y, test_p[test_idx]),
            "disclosure_shadow_validation": calibration_metrics(val_y, val_p_calibrated[val_idx]),
            "disclosure_shadow_test": calibration_metrics(test_y, test_p_calibrated[test_idx]),
            "fitted_labels": model["calibration"]["fitted_labels"],
            "deployment": "shadow_only_not_used_for_filter_or_label_decisions",
            "note": "Platt scaling fit on held-out predictions; raw decisions retained until non-regression"
        },
        "validation": {
            "environment_filter": _binary_metrics(val_env_y, val_env_p >= env_threshold),
            "multilabel_on_true_environmental": multilabel_metrics(
                val_y, apply_label_thresholds(val_p[val_idx], classes, label_thresholds), classes),
            "candidate": candidate_metrics(validation, cards, model),
        },
        "test": {
            "environment_filter": _binary_metrics(test_env_y, test_env_p >= env_threshold),
            "multilabel_on_true_environmental": multilabel_metrics(
                test_y, apply_label_thresholds(test_p[test_idx], classes, label_thresholds), classes),
            "candidate": candidate_metrics(test, cards, model),
        },
        "model": {"classes": classes, "knowledge_cards": len(cards), **model["training_stats"],
                  "taxonomy_labels": len(standards),
                  "zero_shot_only_labels": sorted({s["gri_code"] for s in standards} - set(classes)),
                  "data_policy": "existing_data_only_no_synthetic_samples"},
    }
    return report


def apply_manifest_split(records, manifest):
    """Áp assignment đã khóa vào một biến thể samples mà không ghi đè split production."""
    assignment = manifest["assignment"]
    unknown = sorted({str(r["company_id"]) for r in records} - set(assignment))
    if unknown:
        raise ValueError(f"Samples có company không nằm trong manifest: {unknown}")
    rows = {name: [] for name in ("train", "validation", "calibration", "test")}
    for record in records:
        split = assignment[str(record["company_id"])]
        rows[split].append({**record, "split": split})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Đánh giá baseline + candidate trên split cố định")
    ap.add_argument("--out", default=str(ROOT / "reports" / "baseline_report.json"))
    ap.add_argument("--hierarchical", action="store_true", help="thử nghiệm cổng Standard -> Disclosure")
    ap.add_argument("--include-env-hard-negatives", action="store_true",
                    help="thử nghiệm: coi mọi block ENV không mã là negative; không dùng trước adjudication")
    ap.add_argument("--estimator", choices=("logreg", "sgd"), default="logreg")
    ap.add_argument("--no-refit", action="store_true",
                    help="không refit classifier với calibration split sau khi fit calibrator")
    ap.add_argument("--samples", help="biến thể samples để shadow-evaluate theo manifest cố định")
    ap.add_argument("--manifest", default=str(ROOT / "data" / "processed" / "split_manifest.json"))
    a = ap.parse_args()
    standards = json.loads(Path("kb/gri_env_standards.json").read_text(encoding="utf-8"))
    if a.samples:
        manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        split_rows = apply_manifest_split(read_jsonl(a.samples), manifest)
        train, validation = split_rows["train"], split_rows["validation"]
        calibration, test = split_rows["calibration"], split_rows["test"]
    else:
        train, validation = read_jsonl(F_TRAIN), read_jsonl(F_VALIDATION)
        calibration, test = read_jsonl(F_CALIBRATION), read_jsonl(F_TEST)
    report = evaluate(train, validation, calibration, test, standards,
                      {"hierarchical": a.hierarchical,
                       "include_env_hard_negatives": a.include_env_hard_negatives,
                       "estimator": a.estimator}, refit_after_calibration=not a.no_refit)
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"thresholds": report["thresholds"], "validation": report["validation"],
                      "test": report["test"]}, ensure_ascii=False, indent=2))
    print("Report:", dst)


if __name__ == "__main__":
    main()

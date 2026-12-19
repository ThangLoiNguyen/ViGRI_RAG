"""Compare Logistic Regression regularization and decision policies on validation only.

This experiment deliberately does not load the test split. Thresholds are selected from
validation company groups and the output includes support/coverage so high precision is
not confused with a useful classifier.
"""
import json

import numpy as np
from sklearn.metrics import (fbeta_score, precision_score, recall_score,
                             precision_recall_fscore_support)
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import F_CALIBRATION, F_TRAIN, F_VALIDATION, ROOT, read_jsonl
from vigri.d4_baseline import fit_baseline, predict_baseline


def choose_global_threshold(y, p, min_precision=None):
    candidates = np.arange(0.05, 1.001, 0.01)
    rows = []
    for t in candidates:
        pred = p >= t
        precision = precision_score(y, pred, average="micro", zero_division=0)
        recall = recall_score(y, pred, average="micro", zero_division=0)
        f1 = fbeta_score(y, pred, beta=1, average="micro", zero_division=0)
        rows.append({"threshold": float(t), "precision": float(precision), "recall": float(recall),
                     "micro_f1": float(f1), "predicted_labels": int(pred.sum())})
    if min_precision is None:
        return max(rows, key=lambda x: (x["micro_f1"], x["precision"], -x["threshold"]))
    valid = [r for r in rows if r["precision"] >= min_precision and r["predicted_labels"] >= 10]
    return max(valid, key=lambda x: (x["recall"], x["precision"], -x["threshold"])) if valid else None


def score_policy(y, p, classes, thresholds, disclosure_rows):
    pred = p >= np.asarray([thresholds[c] for c in classes])
    per_p, per_r, per_f, support = precision_recall_fscore_support(y, pred, average=None, zero_division=0)
    labeled = np.any(y, axis=1)
    return {
        "thresholds": thresholds,
        "micro_precision": float(precision_score(y, pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y, pred, average="micro", zero_division=0)),
        "micro_f1": float(fbeta_score(y, pred, beta=1, average="micro", zero_division=0)),
        "exact_match_disclosure": float(np.mean(np.all(y[labeled] == pred[labeled], axis=1))) if labeled.any() else None,
        "empty_prediction_rate_on_disclosure": float(np.mean(~pred[labeled].any(axis=1))) if labeled.any() else None,
        "predicted_labels": int(pred.sum()), "gold_labels": int(y.sum()),
        "disclosure_blocks": int(labeled.sum()), "validation_rows": len(disclosure_rows),
        "per_label": {code: {"precision": float(per_p[i]), "recall": float(per_r[i]),
                             "f1": float(per_f[i]), "support": int(support[i]),
                             "threshold": float(thresholds[code])}
                       for i, code in enumerate(classes)},
    }


def main():
    train = read_jsonl(F_TRAIN)
    calibration = read_jsonl(F_CALIBRATION)
    validation = read_jsonl(F_VALIDATION)
    env = [r for r in validation if r["is_environmental"]]
    outputs = {"protocol": {"split": "validation_only", "test_loaded": False,
                             "validation_companies": sorted({r["company_id"] for r in validation}),
                             "training_rows": len(train), "calibration_rows": len(calibration),
                             "validation_rows": len(validation), "environmental_validation_rows": len(env)},
               "models": {}}
    current = json.loads((ROOT / "reports" / "baseline_report_2026-12-16_v2.json").read_text(encoding="utf-8"))
    current_thresholds = current.get("thresholds", {}).get("disclosure_per_label", {})
    # Production refit on train + calibration. Calibration is shadow-only and is
    # intentionally excluded from threshold selection.
    configurations = tuple((f"logreg_c_{c:g}", {"estimator": "logreg", "logreg_c": c})
                           for c in (0.25, 1.0, 4.0, 16.0))
    for name, options in configurations:
        print(f"Fitting {name} on train + calibration...", flush=True)
        model = fit_baseline(train + calibration, **options)
        print(f"Scoring {name} on validation...", flush=True)
        _, probabilities = predict_baseline(model, env)
        classes = model["classes"]
        mlb = MultiLabelBinarizer(classes=classes).fit([classes])
        y = mlb.transform([[c for c in r["labels"] if c in classes] for r in env])
        f1_threshold = choose_global_threshold(y, probabilities)
        precision90_threshold = choose_global_threshold(y, probabilities, min_precision=0.90)
        policies = {
            "micro_f1_global": score_policy(y, probabilities, classes,
                                              {c: f1_threshold["threshold"] for c in classes}, env),
        }
        if precision90_threshold:
            policies["micro_precision_at_least_90_global"] = score_policy(
                y, probabilities, classes,
                {c: precision90_threshold["threshold"] for c in classes}, env)
        else:
            policies["micro_precision_at_least_90_global"] = None
        if set(current_thresholds) == set(classes):
            policies["current_per_label_thresholds"] = score_policy(
                y, probabilities, classes, current_thresholds, env)
        outputs["models"][name] = {
            "estimator_options": options,
            "global_f1_threshold_selection": f1_threshold,
            "global_precision_90_threshold_selection": precision90_threshold,
            "policies": policies,
        }
    out = ROOT / "reports" / "validation_decision_policy_experiment_2026-12-18.json"
    out.write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    print(json.dumps({name: {"f1": item["policies"]["micro_f1_global"]["micro_f1"],
                             "precision90": (item["policies"]["micro_precision_at_least_90_global"] or {}).get("micro_precision"),
                             "exact": item["policies"]["micro_f1_global"]["exact_match_disclosure"],
                             "empty_rate": item["policies"]["micro_f1_global"]["empty_prediction_rate_on_disclosure"]}
                      for name, item in outputs["models"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

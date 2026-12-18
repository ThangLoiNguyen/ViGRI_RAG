"""Evaluate word-only TF-IDF with the existing shrunk per-label threshold rule.

Uses train + calibration for fitting and validation for threshold selection.
The official test split is never loaded.
"""
import json

from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import F_CALIBRATION, F_TRAIN, F_VALIDATION, ROOT, read_jsonl
from vigri.d4_baseline import fit_baseline, predict_baseline
from vigri.evaluate import (apply_label_thresholds, multilabel_metrics,
                             tune_label_threshold, tune_per_label_thresholds)


def main():
    train = read_jsonl(F_TRAIN)
    calibration = read_jsonl(F_CALIBRATION)
    validation = [row for row in read_jsonl(F_VALIDATION) if row["is_environmental"]]
    model = fit_baseline(train + calibration, logreg_c=4.0, feature_mode="word")
    _, probabilities = predict_baseline(model, validation)
    classes = model["classes"]
    mlb = MultiLabelBinarizer(classes=classes).fit([classes])
    y = mlb.transform([[code for code in row["labels"] if code in classes]
                       for row in validation])
    global_threshold = tune_label_threshold(y, probabilities)
    thresholds = tune_per_label_thresholds(y, probabilities, classes, global_threshold)
    prediction = apply_label_thresholds(probabilities, classes, thresholds)
    result = {
        "protocol": {
            "split": "validation_only",
            "test_loaded": False,
            "feature_mode": "word",
            "estimator": "logreg",
            "logreg_c": 4.0,
            "threshold_rule": "existing validation-tuned per-label F1 with support shrinkage",
            "train_rows": len(train),
            "calibration_rows": len(calibration),
            "validation_disclosure_blocks": len(validation),
            "validation_companies": sorted({str(row["company_id"]) for row in validation}),
        },
        "global_threshold": float(global_threshold),
        "thresholds": thresholds,
        "metrics": multilabel_metrics(y, prediction, classes),
        "support": {code: int(y[:, i].sum()) for i, code in enumerate(classes)},
    }
    dst = ROOT / "reports" / "validation_word_feature_policy_2026-12-18.json"
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Report: {dst}")


if __name__ == "__main__":
    main()

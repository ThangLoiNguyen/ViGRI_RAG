"""Compare TF-IDF feature modes on the locked validation companies only.

The official test split is deliberately not loaded. Results choose at most one
candidate for a single later held-out confirmation; this script never changes
the active runtime policy.
"""
import json

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import F_CALIBRATION, F_TRAIN, F_VALIDATION, ROOT, read_jsonl
from vigri.d4_baseline import fit_baseline, predict_baseline
from scripts.evaluate_validation_decision_policies import choose_global_threshold


def main():
    train = read_jsonl(F_TRAIN)
    calibration = read_jsonl(F_CALIBRATION)
    validation = [row for row in read_jsonl(F_VALIDATION) if row["is_environmental"]]
    results = {
        "protocol": {
            "split": "validation_only",
            "test_loaded": False,
            "feature_modes": ["word", "char", "word_char"],
            "estimator": "logreg",
            "logreg_c": 4.0,
            "training_rows": len(train),
            "calibration_rows": len(calibration),
            "validation_disclosure_blocks": len(validation),
            "validation_companies": sorted({str(row["company_id"]) for row in validation}),
        },
        "models": {},
    }

    for mode in ("word", "char", "word_char"):
        print(f"Fitting TF-IDF {mode} on train + calibration...", flush=True)
        model = fit_baseline(train + calibration, logreg_c=4.0, feature_mode=mode)
        _, probabilities = predict_baseline(model, validation)
        classes = model["classes"]
        mlb = MultiLabelBinarizer(classes=classes).fit([classes])
        y = mlb.transform([[code for code in row["labels"] if code in classes]
                           for row in validation])
        selected = choose_global_threshold(y, probabilities)
        threshold = float(selected["threshold"])
        pred = probabilities >= threshold
        labeled = y.any(axis=1)
        results["models"][mode] = {
            "threshold_selected_on_validation": threshold,
            "micro_precision": float(precision_score(y, pred, average="micro", zero_division=0)),
            "micro_recall": float(recall_score(y, pred, average="micro", zero_division=0)),
            "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
            "exact_match_disclosure": float(np.mean(np.all(y[labeled] == pred[labeled], axis=1))),
            "empty_prediction_rate_on_disclosure": float(np.mean(~pred[labeled].any(axis=1))),
            "predicted_labels": int(pred.sum()),
            "gold_labels": int(y.sum()),
            "per_code_support": {code: int(y[:, i].sum()) for i, code in enumerate(classes)},
        }

    dst = ROOT / "reports" / "validation_feature_mode_experiment_2026-12-18.json"
    dst.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: {metric: value[metric] for metric in
                            ("micro_precision", "micro_recall", "micro_f1", "exact_match_disclosure",
                             "empty_prediction_rate_on_disclosure")}
                      for key, value in results["models"].items()}, indent=2))
    print(f"Report: {dst}")


if __name__ == "__main__":
    main()

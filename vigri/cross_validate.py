"""Group K-fold diagnostic trên corpus phát triển; không dùng external interface holdout."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import (F_BASELINE_REPORT, F_CALIBRATION, F_STANDARDS, F_TRAIN, ROOT,
                          load_standards, assert_no_external_holdout_records, read_jsonl)
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, predict_baseline
from vigri.evaluate import _binary_metrics, apply_label_thresholds, candidate_metrics, multilabel_metrics


def align_multilabel_predictions(probabilities, model_classes, evaluation_classes, thresholds):
    """Apply thresholds and retain a zero column for codes absent from this fold's model."""
    model_pred = apply_label_thresholds(probabilities, model_classes, thresholds)
    positions = {code: index for index, code in enumerate(evaluation_classes)}
    aligned = np.zeros((len(model_pred), len(evaluation_classes)), dtype=bool)
    for index, code in enumerate(model_classes):
        if code in positions:
            aligned[:, positions[code]] = model_pred[:, index]
    return aligned


def run_group_cv(records, standards, n_splits=3, threshold_report=None,
                 include_candidate_metrics=False, progress=print):
    assert_no_external_holdout_records(records, "group cross-validation corpus")
    companies = sorted({str(r["company_id"]) for r in records})
    if n_splits < 2 or n_splits > len(companies):
        raise ValueError(f"n_splits phải trong [2, {len(companies)}]")
    saved = threshold_report or {}
    baseline_options = saved.get("protocol", {}).get("baseline_options", {}) if isinstance(saved, dict) else {}
    baseline_options = {key: baseline_options[key] for key in
                        ("hierarchical", "include_env_hard_negatives", "estimator", "logreg_c", "feature_mode")
                        if key in baseline_options}
    env_threshold = float(saved.get("thresholds", {}).get("environmental", 0.5))
    global_threshold = float(saved.get("thresholds", {}).get("disclosure_global", 0.7))
    per_label = saved.get("thresholds", {}).get("disclosure_per_label", {})
    # Keep every label present in the development corpus in the score vocabulary.
    # A fold that cannot learn a rare label must receive false negatives for it,
    # rather than silently dropping it from the fold's metric denominator.
    evaluation_classes = sorted({code for row in records for code in row["labels"]})
    groups = np.asarray([str(r["company_id"]) for r in records])
    splitter = GroupKFold(n_splits=n_splits)
    folds = []
    for fold_no, (train_idx, held_idx) in enumerate(splitter.split(records, groups=groups), 1):
        started = time.time()
        if progress:
            progress(f"[GroupKFold] fold {fold_no}/{n_splits}: fit {len(train_idx)} train rows, "
                     f"score {len(held_idx)} held-out rows", flush=True)
        train = [records[i] for i in train_idx]
        held = [records[i] for i in held_idx]
        model = fit_baseline(train, **baseline_options)
        classes = model["classes"]
        env_p, label_p = predict_baseline(model, held)
        env_y = np.asarray([bool(r["is_environmental"]) for r in held])
        env_metrics = _binary_metrics(env_y, env_p >= env_threshold)
        idx = np.where(env_y)[0]
        mlb = MultiLabelBinarizer(classes=evaluation_classes); mlb.fit([evaluation_classes])
        y = mlb.transform([held[i]["labels"] for i in idx])
        thresholds = {c: float(per_label.get(c, global_threshold)) for c in classes}
        pred = align_multilabel_predictions(label_p[idx], classes, evaluation_classes, thresholds)
        train_labels = {code for row in train for code in row["labels"]}
        unseen_held_labels = sorted({code for row in held for code in row["labels"]} - set(classes))
        train_companies = {r["company_id"] for r in train}
        held_companies = {r["company_id"] for r in held}
        if train_companies & held_companies:
            raise AssertionError("Company leakage trong GroupKFold")
        fold = {
            "fold": fold_no, "train_records": len(train), "heldout_records": len(held),
            "train_companies": len(train_companies), "heldout_companies": sorted(held_companies),
            "model_label_count": len(classes),
            "train_missing_development_labels": sorted(set(evaluation_classes) - train_labels),
            "heldout_gold_labels_unseen_to_model": unseen_held_labels,
            "environment": env_metrics,
            "multilabel": multilabel_metrics(y, pred, classes),
            "fit_and_score_seconds": round(time.time() - started, 2),
        }
        if include_candidate_metrics:
            cards = build_cards(standards, train)
            fold["candidate"] = candidate_metrics(held, cards, model)
        folds.append(fold)
        if progress:
            progress(f"[GroupKFold] fold {fold_no}/{n_splits} done in "
                     f"{fold['fit_and_score_seconds']:.1f}s; disclosure micro-F1="
                     f"{fold['multilabel']['micro_f1']:.4f}", flush=True)
    paths = {
        "environment_f1": ("environment", "f1"),
        "environment_recall": ("environment", "recall"),
        "multilabel_micro_f1": ("multilabel", "micro_f1"),
        "multilabel_macro_f1_supported": ("multilabel", "macro_f1_supported"),
        "exact_match_disclosure": ("multilabel", "exact_match_disclosure_blocks"),
    }
    if include_candidate_metrics:
        paths["fused_candidate_recall"] = ("candidate", "fused_label_recall")
    aggregate = {}
    for name, (section, metric) in paths.items():
        values = [float(f[section][metric]) for f in folds]
        aggregate[name] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                           "min": float(np.min(values)), "max": float(np.max(values))}
    return {
        "protocol": {"kind": "GroupKFold diagnostic", "group": "company_id", "folds": n_splits,
                     "records": len(records), "companies": len(companies),
                     "evaluation_label_vocabulary_size": len(evaluation_classes),
                     "unseen_gold_labels_counted_as_false_negatives": True,
                     "data_splits": ["train", "calibration"],
                     "validation_records_used_for_cv": False, "test_records_used_for_cv": False,
                     "candidate_metrics_included": include_candidate_metrics,
                     "threshold_source": "locked baseline report selected on separate validation split",
                     "external_holdout_used": False,
                     "note": "Diagnostic stability only; not a replacement for locked final test."},
        "aggregate": aggregate, "folds": folds,
    }


def main():
    ap = argparse.ArgumentParser(description="Group K-fold theo doanh nghiệp trên corpus phát triển")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--include-retrieval", action="store_true",
                    help="Tính thêm retrieval trên từng fold; tốn thời gian, mặc định tắt vì có ablation riêng.")
    ap.add_argument("--out", default=str(ROOT / "reports" / "group_cv_development_only_2026-12-18.json"))
    a = ap.parse_args()
    # CV only on development-fit splits. The validation split supplies the already
    # locked thresholds; neither validation nor test rows enter any CV fold.
    records = read_jsonl(F_TRAIN) + read_jsonl(F_CALIBRATION)
    standards = load_standards()
    saved = json.loads(F_BASELINE_REPORT.read_text(encoding="utf-8")) if F_BASELINE_REPORT.exists() else {}
    report = run_group_cv(records, standards, a.folds, saved,
                          include_candidate_metrics=a.include_retrieval)
    dst = Path(a.out); dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    print("Report:", dst)


if __name__ == "__main__":
    main()

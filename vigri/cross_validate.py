"""Group K-fold diagnostic trên corpus phát triển; không dùng external interface holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import (F_BASELINE_REPORT, F_SAMPLES, F_STANDARDS, ROOT,
                          assert_no_external_holdout_records, read_jsonl)
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, predict_baseline
from vigri.evaluate import _binary_metrics, apply_label_thresholds, candidate_metrics, multilabel_metrics


def run_group_cv(records, standards, n_splits=3, threshold_report=None):
    assert_no_external_holdout_records(records, "group cross-validation corpus")
    companies = sorted({str(r["company_id"]) for r in records})
    if n_splits < 2 or n_splits > len(companies):
        raise ValueError(f"n_splits phải trong [2, {len(companies)}]")
    saved = threshold_report or {}
    env_threshold = float(saved.get("thresholds", {}).get("environmental", 0.5))
    global_threshold = float(saved.get("thresholds", {}).get("disclosure_global", 0.7))
    per_label = saved.get("thresholds", {}).get("disclosure_per_label", {})
    groups = np.asarray([str(r["company_id"]) for r in records])
    splitter = GroupKFold(n_splits=n_splits)
    folds = []
    for fold_no, (train_idx, held_idx) in enumerate(splitter.split(records, groups=groups), 1):
        train = [records[i] for i in train_idx]
        held = [records[i] for i in held_idx]
        model = fit_baseline(train)
        classes = model["classes"]
        env_p, label_p = predict_baseline(model, held)
        env_y = np.asarray([bool(r["is_environmental"]) for r in held])
        env_metrics = _binary_metrics(env_y, env_p >= env_threshold)
        idx = np.where(env_y)[0]
        mlb = MultiLabelBinarizer(classes=classes); mlb.fit([classes])
        y = mlb.transform([[c for c in held[i]["labels"] if c in classes] for i in idx])
        thresholds = {c: float(per_label.get(c, global_threshold)) for c in classes}
        pred = apply_label_thresholds(label_p[idx], classes, thresholds)
        cards = build_cards(standards, train)
        train_companies = {r["company_id"] for r in train}
        held_companies = {r["company_id"] for r in held}
        if train_companies & held_companies:
            raise AssertionError("Company leakage trong GroupKFold")
        folds.append({
            "fold": fold_no, "train_records": len(train), "heldout_records": len(held),
            "train_companies": len(train_companies), "heldout_companies": sorted(held_companies),
            "environment": env_metrics,
            "multilabel": multilabel_metrics(y, pred, classes),
            "candidate": candidate_metrics(held, cards, model),
        })
    paths = {
        "environment_f1": ("environment", "f1"),
        "environment_recall": ("environment", "recall"),
        "multilabel_micro_f1": ("multilabel", "micro_f1"),
        "multilabel_macro_f1_supported": ("multilabel", "macro_f1_supported"),
        "exact_match_disclosure": ("multilabel", "exact_match_disclosure_blocks"),
        "fused_candidate_recall": ("candidate", "fused_label_recall"),
    }
    aggregate = {}
    for name, (section, metric) in paths.items():
        values = [float(f[section][metric]) for f in folds]
        aggregate[name] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                           "min": float(np.min(values)), "max": float(np.max(values))}
    return {
        "protocol": {"kind": "GroupKFold diagnostic", "group": "company_id", "folds": n_splits,
                     "records": len(records), "companies": len(companies),
                     "threshold_source": "locked baseline report", "external_holdout_used": False,
                     "note": "Diagnostic stability only; not a replacement for locked final test."},
        "aggregate": aggregate, "folds": folds,
    }


def main():
    ap = argparse.ArgumentParser(description="Group K-fold theo doanh nghiệp trên corpus phát triển")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "reports" / "group_cv_report.json"))
    a = ap.parse_args()
    records = read_jsonl(F_SAMPLES)
    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    saved = json.loads(F_BASELINE_REPORT.read_text(encoding="utf-8")) if F_BASELINE_REPORT.exists() else {}
    report = run_group_cv(records, standards, a.folds, saved)
    dst = Path(a.out); dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    print("Report:", dst)


if __name__ == "__main__":
    main()

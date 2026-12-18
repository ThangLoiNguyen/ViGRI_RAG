"""Validation-only experiment for a sparse text/code pair reranker.

This is a research candidate, not a production path. It trains only on the
existing train + calibration expert labels, keeps the frozen validation
companies for evaluation, and never reads test rows.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (fbeta_score, precision_recall_fscore_support,
                             precision_score, recall_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vigri.common import (F_BASELINE_REPORT, F_CALIBRATION, F_CONTRASTS, F_SAMPLES,
                          F_STANDARDS, F_TRAIN, F_VALIDATION, load_standards,
                          read_jsonl)
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, predict_baseline
from vigri.d4_retrieve import retrieve
from vigri.d5_classify import fuse_candidates, limit_candidates_by_standard


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _card_text(card, contrasts):
    code = card["gri_code"]
    distinctions = [edge["distinction"] for edge in contrasts
                    if code in edge.get("codes", [])]
    fields = [
        f"[CODE] {code} [STANDARD] {card.get('standard', '')}",
        f"[TITLE] {card.get('title_vi', '')}. {card.get('title_en', '')}",
        f"[DESCRIPTION] {card.get('description', '')}",
        "[REQUIREMENTS] " + "; ".join(card.get("reporting_requirements", [])),
        "[INCLUDE] " + "; ".join(card.get("inclusion_cues", [])),
        "[EXCLUDE] " + "; ".join(card.get("exclusion_notes", [])),
        "[CONTRAST] " + "; ".join(distinctions),
    ]
    return " ".join(fields)


def _pair_text(record, card_text):
    return (f"[SECTION] {record.get('section_title', '')} "
            f"{record.get('subsection_title', '')} [TARGET] "
            f"{record.get('target_text', '')} [GRI CARD] {card_text}")


def _pair_matrix(vectorizers, texts, fit=False):
    if fit:
        matrices = [vectorizer.fit_transform(texts) for vectorizer in vectorizers]
    else:
        matrices = [vectorizer.transform(texts) for vectorizer in vectorizers]
    return hstack(matrices, format="csr", dtype=np.float32)


def _metrics(records, classes, pred):
    gold = np.zeros((len(records), len(classes)), dtype=np.uint8)
    index = {code: j for j, code in enumerate(classes)}
    for i, row in enumerate(records):
        for code in row.get("labels", []):
            if code in index:
                gold[i, index[code]] = 1
    p, r, f, support = precision_recall_fscore_support(
        gold, pred, average=None, zero_division=0)
    return {
        "micro_precision": float(precision_score(gold, pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(gold, pred, average="micro", zero_division=0)),
        "micro_f1": float(fbeta_score(gold, pred, beta=1, average="micro", zero_division=0)),
        "macro_f1_supported": float(np.mean(f[support > 0])) if np.any(support > 0) else 0.0,
        "exact_match_disclosure": float(np.mean(np.all(gold[gold.any(axis=1)] ==
                                                          pred[gold.any(axis=1)], axis=1)))
        if np.any(gold.any(axis=1)) else 0.0,
        "per_label": {code: {"precision": float(p[j]), "recall": float(r[j]),
                             "f1": float(f[j]), "support": int(support[j])}
                      for j, code in enumerate(classes)},
    }


def run_experiment(train_rows, validation_rows, standards, contrasts, baseline_report,
                   max_train_rows=0):
    fit_rows = train_rows + [r for r in read_jsonl(F_CALIBRATION)]
    if max_train_rows:
        fit_rows = fit_rows[:max_train_rows]

    baseline_options = baseline_report.get("protocol", {}).get("baseline_options", {})
    options = {key: baseline_options[key] for key in
               ("hierarchical", "include_env_hard_negatives", "estimator", "logreg_c", "feature_mode")
               if key in baseline_options}
    baseline = fit_baseline(fit_rows, **options)
    classes = list(baseline["classes"])
    card_by_code = {card["gri_code"]: card for card in standards
                    if card.get("gri_code") in set(classes)}
    class_cards = {code: _card_text(card_by_code[code], contrasts)
                   for code in classes if code in card_by_code}
    classes = [code for code in classes if code in class_cards]
    fit_disclosures = [row for row in fit_rows if row.get("labels")]
    validation = [row for row in validation_rows if row.get("is_environmental")]

    pair_texts, pair_y = [], []
    for row in fit_disclosures:
        labels = set(row.get("labels", []))
        for code in classes:
            pair_texts.append(_pair_text(row, class_cards[code]))
            pair_y.append(int(code in labels))
    if not pair_y or len(set(pair_y)) < 2:
        raise ValueError("Không đủ positive/negative pair để fit reranker")

    vectorizers = [
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                        sublinear_tf=True, max_features=50_000, dtype=np.float32),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                        sublinear_tf=True, max_features=50_000, dtype=np.float32),
    ]
    X_train = _pair_matrix(vectorizers, pair_texts, fit=True)
    reranker = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500)
    reranker.fit(X_train, np.asarray(pair_y, dtype=np.uint8))

    _, baseline_probs = predict_baseline(baseline, validation)
    candidate_policy = baseline_report.get("protocol", {}).get("candidate_policy", {})
    retriever_k = int(candidate_policy.get("retriever_k", 5))
    baseline_min = float(candidate_policy.get("baseline_min_score", 0.05))
    extra = int(candidate_policy.get("baseline_extra", 3))
    cap = int(candidate_policy.get("max_candidates", 8))
    kb_cards = build_cards(standards, fit_rows)
    retrieved = retrieve(validation, kb_cards, top_k=retriever_k)

    candidate_codes = []
    for row, probs, retrieval in zip(validation, baseline_probs, retrieved):
        scores = dict(zip(baseline["classes"], map(float, probs)))
        fused = fuse_candidates(retrieval["candidates"], scores,
                                n_extra=extra, min_score=baseline_min)
        candidate_codes.append(limit_candidates_by_standard([fused], cap))

    score_pairs = []
    pair_positions = []
    for i, (row, codes) in enumerate(zip(validation, candidate_codes)):
        for code in codes:
            if code in class_cards:
                pair_positions.append((i, code))
                score_pairs.append(_pair_text(row, class_cards[code]))
    X_val = _pair_matrix(vectorizers, score_pairs)
    pair_probs = reranker.predict_proba(X_val)[:, 1] if score_pairs else np.zeros(0)
    rerank_scores = np.zeros((len(validation), len(classes)), dtype=np.float32)
    index = {code: j for j, code in enumerate(classes)}
    for (i, code), score in zip(pair_positions, pair_probs):
        rerank_scores[i, index[code]] = score

    thresholds = baseline_report.get("thresholds", {}).get("disclosure_per_label", {})
    baseline_thresholds = np.asarray([
        float(thresholds.get(code, baseline_report.get("thresholds", {}).get(
            "disclosure_global", 0.7))) for code in classes])
    baseline_pred = (baseline_probs[:, [baseline["classes"].index(c) for c in classes]]
                     >= baseline_thresholds[None, :])
    candidate_mask = np.zeros_like(baseline_pred, dtype=bool)
    for i, codes in enumerate(candidate_codes):
        for code in codes:
            if code in index:
                candidate_mask[i, index[code]] = True
    baseline_candidate_pred = baseline_pred & candidate_mask

    y_val = np.zeros_like(baseline_pred, dtype=np.uint8)
    for i, row in enumerate(validation):
        for code in row.get("labels", []):
            if code in index:
                y_val[i, index[code]] = 1
    candidate_recall = (float(np.sum(y_val.astype(bool) & candidate_mask) / np.sum(y_val))
                        if np.sum(y_val) else 0.0)
    choices = []
    for threshold in np.arange(0.05, 0.951, 0.025):
        pred = (rerank_scores >= threshold) & candidate_mask
        score = fbeta_score(y_val, pred, beta=1, average="micro", zero_division=0)
        choices.append((float(score), float(threshold), pred))
    _, selected_threshold, rerank_pred = max(choices, key=lambda item: (item[0], -item[1]))

    return {
        "protocol": {
            "kind": "sparse pairwise text-code reranker; research only",
            "training_splits": ["train", "calibration"],
            "validation_companies": sorted({r.get("company_id") for r in validation}),
            "test_loaded": False,
            "test_rows_used": False,
            "training_pair_count": len(pair_y),
            "training_positive_pairs": int(sum(pair_y)),
            "training_negative_pairs": int(len(pair_y) - sum(pair_y)),
            "training_class_count": len(classes),
            "model": "TF-IDF word+char pair text + balanced LogisticRegression",
            "card_fields": ["title", "description", "requirements", "inclusion cues",
                            "exclusion notes", "taxonomy contrasts"],
            "candidate_policy": {"retriever_k": retriever_k, "baseline_min_score": baseline_min,
                                 "baseline_extra": extra, "candidate_cap": cap},
            "threshold_selection": "micro-F1 selected on validation; reported metrics are in-sample selection diagnostics",
            "max_train_rows": max_train_rows or None,
        },
        "candidate_coverage_recall": candidate_recall,
        "validation_metrics": {
            "baseline_uncapped": _metrics(validation, classes, baseline_pred),
            "baseline_with_candidates": _metrics(validation, classes, baseline_candidate_pred),
            "pair_reranker_with_candidates": _metrics(validation, classes, rerank_pred),
        },
        "reranker_selected_threshold": selected_threshold,
        "provenance": {
            "samples_sha256": _hash(F_SAMPLES),
            "taxonomy_sha256": _hash(F_STANDARDS),
            "contrasts_sha256": _hash(F_CONTRASTS),
            "baseline_report": str(F_BASELINE_REPORT),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "reports" / "pairwise_reranker_validation_2026-12-18.json"))
    parser.add_argument("--max-train-rows", type=int, default=0,
                        help="Optional deterministic cap for a smoke run; 0 uses all development training rows")
    args = parser.parse_args()
    baseline_report = json.loads(F_BASELINE_REPORT.read_text(encoding="utf-8"))
    result = run_experiment(read_jsonl(F_TRAIN), read_jsonl(F_VALIDATION),
                            load_standards(), json.loads(F_CONTRASTS.read_text(encoding="utf-8")),
                            baseline_report, args.max_train_rows)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"protocol": result["protocol"],
               "candidate_coverage_recall": result["candidate_coverage_recall"],
               "reranker_selected_threshold": result["reranker_selected_threshold"],
               "metrics": {name: {key: value for key, value in metrics.items()
                                   if key != "per_label"}
                           for name, metrics in result["validation_metrics"].items()}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()

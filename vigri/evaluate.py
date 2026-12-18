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

from vigri.common import (F_BASELINE_REPORT, F_CALIBRATION, F_TEST, F_TRAIN, F_VALIDATION, ROOT, read_jsonl,
                          assert_no_external_holdout_records)
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, fit_calibration, predict_baseline
from vigri.d4_retrieve import (DEFAULT_GLOBAL_HEDGE, DEFAULT_MAX_STANDARDS,
                               DEFAULT_RELATIVE_THRESHOLD, DEFAULT_SCORE_FLOOR,
                               TfidfBackend, card_chunks, retrieve, retrieve_hierarchical,
                               score_hierarchical_profiles)
from vigri.d5_classify import fuse_candidates, limit_candidates_by_standard

CANDIDATE_BASELINE_MIN_SCORE = 0.05  # khóa sau grid search trên validation
CANDIDATE_BASELINE_EXTRA = 3  # must match fuse_candidates production default


def apply_manifest_split(records, manifest):
    """Group rows by the frozen company assignment; never infer or tune a split here."""
    assignment = manifest.get("assignment", {})
    if not isinstance(assignment, dict) or not assignment:
        raise ValueError("Manifest thiếu company assignment")
    rows = {name: [] for name in ("train", "validation", "calibration", "test")}
    for record in records:
        company = str(record.get("company_id", ""))
        split = assignment.get(company)
        if split not in rows:
            raise ValueError(f"Company không có split hợp lệ trong manifest: {company}")
        rows[split].append({**record, "split": split})
    # Ensure no company can appear in more than one output partition.
    owners = {}
    for split, items in rows.items():
        for item in items:
            company = str(item.get("company_id", ""))
            if company in owners and owners[company] != split:
                raise ValueError(f"Rò rỉ company giữa split: {company}")
            owners[company] = split
    return rows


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


def candidate_metrics(records, cards, model, retrieval_policy=None, backend=None,
                      baseline_predictions=None, scored_profiles=None):
    policy = {"score_floor": DEFAULT_SCORE_FLOOR,
              "relative_threshold": DEFAULT_RELATIVE_THRESHOLD,
              "max_standards": DEFAULT_MAX_STANDARDS,
              "global_hedge": DEFAULT_GLOBAL_HEDGE, "max_candidates": 7,
              "retrieval_type": "hierarchical_standard_threshold_with_global_hedge",
              "retriever_k": 5}
    policy.update(retrieval_policy or {})
    labeled = [r for r in records if r["labels"]]
    if not labeled:
        return {"records": 0, "retrieval_policy": {
                    "type": policy["retrieval_type"],
                    **policy},
                "retriever_label_recall": 0.0, "fused_label_recall": 0.0,
                "retriever_all_labels": 0.0, "fused_all_labels": 0.0}
    if policy["retrieval_type"] == "flat_top_k":
        retr = retrieve(labeled, cards, top_k=policy["retriever_k"])
    else:
        retr = retrieve_hierarchical(labeled, cards, score_floor=policy["score_floor"],
                                     relative_threshold=policy["relative_threshold"],
                                     max_standards=policy["max_standards"],
                                     max_candidates=policy["max_candidates"],
                                     global_hedge=policy["global_hedge"], backend=backend,
                                     scored_profiles=scored_profiles)
    _, probs = (None, baseline_predictions) if baseline_predictions is not None else predict_baseline(model, labeled)
    hit_r = hit_fu = hit_f = total = all_r = all_fu = all_f = cap_lost = 0
    baseline_hits = baseline_misses = retriever_rescued = 0
    per_label = {c: {"support": 0, "retriever_hits": 0, "fused_uncapped_hits": 0,
                     "fused_hits": 0, "cap_losses": 0, "baseline_hits": 0,
                     "baseline_misses": 0, "retriever_rescued_baseline_misses": 0}
                    for c in model["classes"]}
    candidate_sizes = []
    for row, rr, pr in zip(labeled, retr, probs):
        truth = set(row["labels"])
        rcodes = {c["gri_code"] for c in rr["candidates"]}
        scores = {c: float(v) for c, v in zip(model["classes"], pr)}
        baseline_codes = {code for code, _ in sorted(
            ((code, score) for code, score in scores.items()
             if score >= CANDIDATE_BASELINE_MIN_SCORE), key=lambda item: -item[1]
        )[:CANDIDATE_BASELINE_EXTRA]}
        fused = fuse_candidates(rr["candidates"], scores, n_extra=CANDIDATE_BASELINE_EXTRA,
                                min_score=CANDIDATE_BASELINE_MIN_SCORE)
        fcodes_uncapped = {c["gri_code"] for c in fused}
        max_candidates = int(policy["max_candidates"])
        fcodes = set(limit_candidates_by_standard([fused], max_candidates))
        candidate_sizes.append(len(fcodes))
        lost_to_cap = truth & (fcodes_uncapped - fcodes)
        hit_r += len(truth & rcodes); hit_fu += len(truth & fcodes_uncapped)
        hit_f += len(truth & fcodes); total += len(truth); cap_lost += len(lost_to_cap)
        all_r += truth <= rcodes; all_fu += truth <= fcodes_uncapped; all_f += truth <= fcodes
        missed_by_baseline = truth - baseline_codes
        rescued_by_retriever = missed_by_baseline & rcodes
        baseline_hits += len(truth & baseline_codes)
        baseline_misses += len(missed_by_baseline)
        retriever_rescued += len(rescued_by_retriever)
        for code in truth:
            stat = per_label.setdefault(code, {"support": 0, "retriever_hits": 0,
                                               "fused_uncapped_hits": 0, "fused_hits": 0,
                                               "cap_losses": 0, "baseline_hits": 0,
                                               "baseline_misses": 0,
                                               "retriever_rescued_baseline_misses": 0})
            stat["support"] += 1
            stat["retriever_hits"] += code in rcodes
            stat["fused_uncapped_hits"] += code in fcodes_uncapped
            stat["fused_hits"] += code in fcodes
            stat["cap_losses"] += code in lost_to_cap
            stat["baseline_hits"] += code in baseline_codes
            stat["baseline_misses"] += code not in baseline_codes
            stat["retriever_rescued_baseline_misses"] += code in rescued_by_retriever
    for stat in per_label.values():
        n = stat["support"]
        stat["retriever_recall"] = stat["retriever_hits"] / n if n else None
        stat["fused_uncapped_recall"] = stat["fused_uncapped_hits"] / n if n else None
        stat["fused_recall"] = stat["fused_hits"] / n if n else None
        stat["cap_loss_rate"] = stat["cap_losses"] / n if n else None
        stat["baseline_recall"] = stat["baseline_hits"] / n if n else None
        stat["retriever_rescue_recall_on_baseline_misses"] = (
            stat["retriever_rescued_baseline_misses"] / stat["baseline_misses"]
            if stat["baseline_misses"] else None)
    return {"records": len(labeled), "retrieval_policy": {
                "type": policy["retrieval_type"],
                **policy},
            "fused_max_candidates": int(policy["max_candidates"]),
            "mean_fused_candidates": float(np.mean(candidate_sizes)),
            "retriever_label_recall": hit_r / total,
            "baseline_label_recall": baseline_hits / total,
            "baseline_missed_labels": baseline_misses,
            "retriever_rescued_baseline_misses": retriever_rescued,
            "retriever_rescue_recall_on_baseline_misses": (
                retriever_rescued / baseline_misses if baseline_misses else None),
            "fused_uncapped_label_recall": hit_fu / total,
            "fused_label_recall": hit_f / total,
            "candidate_cap_label_loss": cap_lost / total,
            "retriever_all_labels": all_r / len(labeled),
            "fused_uncapped_all_labels": all_fu / len(labeled),
            "fused_all_labels": all_f / len(labeled), "per_label": dict(sorted(per_label.items()))}


def tune_retrieval_policy(validation, cards, model):
    """Chọn ngưỡng retrieval trên validation; test chỉ nhận policy đã khóa."""
    chunks = [chunk for card in cards for chunk in card_chunks(card)]
    backend = TfidfBackend().fit([chunk[3] for chunk in chunks])
    labeled = [row for row in validation if row["labels"]]
    profiles, backend = score_hierarchical_profiles(labeled, cards, backend)
    _, probabilities = predict_baseline(model, labeled)
    choices = []
    selection_metrics = []
    for floor in (0.005, 0.015, 0.03):
        for relative in (0.40, 0.55, 0.70):
            for hedge in (1, 2):
                for cap in (7, 8):
                    policy = {"score_floor": floor, "relative_threshold": relative,
                              "max_standards": DEFAULT_MAX_STANDARDS,
                              "global_hedge": hedge, "max_candidates": cap}
                    metrics = candidate_metrics(labeled, cards, model, policy, backend,
                                                probabilities, profiles)
                    # Ưu tiên recall và all-label recall; sau đó ít candidate hơn.
                    key = (metrics["fused_label_recall"], metrics["fused_all_labels"],
                           -metrics["mean_fused_candidates"])
                    choices.append((key, policy, metrics))
                    selection_metrics.append({"policy": policy,
                                              "fused_label_recall": metrics["fused_label_recall"],
                                              "fused_all_labels": metrics["fused_all_labels"],
                                              "mean_fused_candidates": metrics["mean_fused_candidates"]})
    for cap in (7, 8):
        flat_policy = {"retrieval_type": "flat_top_k", "retriever_k": 5,
                       "max_candidates": cap}
        flat_metrics = candidate_metrics(labeled, cards, model, flat_policy,
                                         baseline_predictions=probabilities)
        flat_key = (flat_metrics["fused_label_recall"], flat_metrics["fused_all_labels"],
                    -flat_metrics["mean_fused_candidates"])
        choices.append((flat_key, flat_policy, flat_metrics))
        selection_metrics.append({"policy": flat_policy,
                                  "fused_label_recall": flat_metrics["fused_label_recall"],
                                  "fused_all_labels": flat_metrics["fused_all_labels"],
                                  "mean_fused_candidates": flat_metrics["mean_fused_candidates"]})
    _, policy, metrics = max(choices, key=lambda item: item[0])
    return policy, metrics, backend, selection_metrics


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
    retrieval_policy, validation_candidate_metrics, retrieval_backend, policy_grid = tune_retrieval_policy(
        validation, cards, model)

    report = {
        "protocol": {"training_base_records": len(train), "final_training_records": len(final_training),
                     "validation_records": len(validation),
                     "calibration_records": len(calibration), "test_records": len(test), "group_overlap": overlap,
                     "thresholds_selected_on": "validation", "calibration_fitted_on": "calibration",
                     "calibration_protocol": ("held_out_predictions_then_refit_classifier_on_train_plus_calibration"
                                              if refit_after_calibration else "strict_holdout_no_refit"),
                     "test_used_for_tuning": False,
                     "baseline_options": baseline_options,
                     "candidate_policy": {"type": retrieval_policy["retrieval_type"],
                                          **retrieval_policy,
                                          "baseline_min_score": CANDIDATE_BASELINE_MIN_SCORE,
                                          "baseline_min_score_selected_on": "validation",
                                          "retrieval_thresholds_selected_on": "validation",
                                          "selection_objective": "maximize_fused_label_recall_then_all_label_recall_then_minimize_mean_candidates",
                                           "selection_candidates": ["flat_top_k", "hierarchical_threshold_grid"],
                                           "candidate_caps_tested": [7, 8],
                                           "grid": {"score_floor": [0.005, 0.015, 0.03],
                                                   "relative_threshold": [0.4, 0.55, 0.7],
                                                   "global_hedge": [1, 2]}}},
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
            "candidate": validation_candidate_metrics,
            "candidate_policy_grid": policy_grid,
        },
        "test": {
            "environment_filter": _binary_metrics(test_env_y, test_env_p >= env_threshold),
            "multilabel_on_true_environmental": multilabel_metrics(
                test_y, apply_label_thresholds(test_p[test_idx], classes, label_thresholds), classes),
            "candidate": candidate_metrics(test, cards, model, retrieval_policy, retrieval_backend),
        },
        "model": {"classes": classes, "knowledge_cards": len(cards), **model["training_stats"],
                  "taxonomy_labels": len(standards),
                  "zero_shot_only_labels": sorted({s["gri_code"] for s in standards} - set(classes)),
                  "data_policy": "existing_data_only_no_synthetic_samples"},
    }
    return report


def main():
    ap = argparse.ArgumentParser(description="Đánh giá baseline + candidate trên split cố định")
    ap.add_argument("--out", default=str(F_BASELINE_REPORT))
    ap.add_argument("--hierarchical", action="store_true", help="thử nghiệm cổng Standard -> Disclosure")
    ap.add_argument("--include-env-hard-negatives", action="store_true",
                    help="thử nghiệm: coi mọi block ENV không mã là negative; không dùng trước adjudication")
    ap.add_argument("--estimator", choices=("logreg", "sgd"), default="logreg")
    ap.add_argument("--logreg-c", type=float, default=4.0,
                    help="C cho Logistic Regression; chọn trên validation, mặc định 4.0")
    ap.add_argument("--feature-mode", choices=("word", "char", "word_char"), default="word_char",
                    help="TF-IDF word, character, hoặc kết hợp; chọn trên validation")
    ap.add_argument("--no-refit", action="store_true",
                    help="không refit classifier với calibration split sau khi fit calibrator")
    a = ap.parse_args()
    from vigri.common import load_standards
    standards = load_standards()
    train, validation = read_jsonl(F_TRAIN), read_jsonl(F_VALIDATION)
    calibration, test = read_jsonl(F_CALIBRATION), read_jsonl(F_TEST)
    report = evaluate(train, validation, calibration, test, standards,
                      {"hierarchical": a.hierarchical,
                       "include_env_hard_negatives": a.include_env_hard_negatives,
                       "estimator": a.estimator, "logreg_c": a.logreg_c,
                       "feature_mode": a.feature_mode},
                      refit_after_calibration=not a.no_refit)
    corpus_manifest = ROOT / "data" / "processed" / "corpus_manifest.json"
    if corpus_manifest.exists():
        provenance = json.loads(corpus_manifest.read_text(encoding="utf-8"))
        report["corpus_provenance"] = {
            "release_id": provenance.get("release_id"),
            "samples_sha256": provenance.get("artifact", {}).get("sha256"),
            "taxonomy_sha256": provenance.get("taxonomy", {}).get("sha256"),
            "canonical_library_sha256": provenance.get("taxonomy", {}).get("canonical_library_sha256"),
        }
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"thresholds": report["thresholds"], "validation": report["validation"],
                      "test": report["test"]}, ensure_ascii=False, indent=2))
    print("Report:", dst)


if __name__ == "__main__":
    main()

"""Bước 5 - Đánh giá: final record (mục 10), metric 2 tầng, phân tích lỗi (mục 11, 16, 17).

Ký hiệu mục 17:  x_i = (t_i, c_i, m_i);  Y_i ⊆ G;  R(x_i, G) -> C_i^k;  F(x_i, C_i^k, K) -> (Ŷ_i, E_i, A_i)
  Y_i  = gold_labels,  C_i^k = retrieved_labels,  Ŷ_i = predicted_labels,
  E_i  = evidence,     A_i   = abstain

Dùng:
  python s5_evaluate.py
"""
import csv
from collections import Counter, defaultdict

from vigri.common import (OUT, F_ERRORS, F_FINAL, F_METRICS, F_PER_LABEL, F_PRED, PROC, read_jsonl, to_standard,
                    write_json, write_jsonl)


F_BASELINE = OUT / "baseline_predictions.jsonl"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def multilabel_scores(pairs):
    """pairs: list of (gold_set, pred_set). Trả micro P/R/F1, macro F1 và đếm theo nhãn."""
    per = defaultdict(lambda: [0, 0, 0])
    for g, p in pairs:
        for l in g & p:
            per[l][0] += 1
        for l in p - g:
            per[l][1] += 1
        for l in g - p:
            per[l][2] += 1
    tp, fp, fn = (sum(v[i] for v in per.values()) for i in range(3))
    micro = prf(tp, fp, fn)
    macro_f1 = round(sum(prf(*v)[2] for v in per.values()) / len(per), 4) if per else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "micro_P": micro[0], "micro_R": micro[1], "micro_F1": micro[2],
            "macro_F1": macro_f1}, per


def main():
    samples = {r["sample_id"]: r for r in read_jsonl(PROC / "samples.jsonl")}
    preds = read_jsonl(F_PRED)

    # Mục 10: final record đủ để tái tạo cả 2 tầng đánh giá
    finals = []
    for p in preds:
        s = samples[p["sample_id"]]
        gold, pred = set(s["labels"]), set(p["final_labels"])
        retrieved = p.get("retriever_candidates", p["candidates"])   # top-k của riêng retriever
        finals.append({
            "sample_id": s["sample_id"],
            "document_id": s["document_id"],
            "page": s["page"],
            "target_text": s["target_text"],
            "gold_is_environmental": s["is_environmental"],
            "gold_labels": s["labels"],
            "retrieved_labels": retrieved,
            "candidate_labels": p["candidates"],                        # ứng viên LLM thực sự thấy
            "predicted_labels": p["final_labels"],
            "uncertain_labels": [l["gri_code"] for l in p.get("predicted_labels", []) if l["decision"] == "UNCERTAIN"],
            "pred_is_environmental": p.get("is_environmental", bool(pred)),
            "evidence": {l["gri_code"]: l["evidence"] for l in p.get("predicted_labels", []) if l["decision"] == "YES"},
            "abstain": p["abstain"],
            "query_type": p.get("query_type"),
            "TP": sorted(gold & pred), "FP": sorted(pred - gold), "FN": sorted(gold - pred),
            "validation_issues": p.get("validation_issues", []),
            "source": p.get("source", "llm"),
            "content_type": s["content_type"],
        })
    write_jsonl(F_FINAL, finals)

    # Tầng 1: retrieval (chỉ sample có gold disclosure)
    with_gold = [f for f in finals if f["gold_labels"]]
    def recall_at(k):
        return round(sum(len(set(f["gold_labels"]) & set(f["retrieved_labels"][:k])) / len(f["gold_labels"])
                         for f in with_gold) / max(len(with_gold), 1), 4)
    def rr(f):
        return next((1 / (i + 1) for i, c in enumerate(f["retrieved_labels"]) if c in f["gold_labels"]), 0.0)
    retrieval = {f"Recall@{k}": recall_at(k) for k in (1, 3, 5)}
    # Trần recall của LLM: nhãn đúng có nằm trong danh sách ứng viên cuối cùng (sau khi kết hợp baseline) không
    retrieval["candidate_recall"] = round(sum(len(set(f["gold_labels"]) & set(f["candidate_labels"]))
                                              / len(f["gold_labels"]) for f in with_gold) / max(len(with_gold), 1), 4)
    retrieval["avg_n_candidates"] = round(sum(len(f["candidate_labels"]) for f in finals) / max(len(finals), 1), 2)
    retrieval["MRR"] = round(sum(rr(f) for f in with_gold) / max(len(with_gold), 1), 4)

    # Tầng 2: classification, mức Disclosure và mức Standard
    disc, per = multilabel_scores([(set(f["gold_labels"]), set(f["predicted_labels"])) for f in finals])
    std, _ = multilabel_scores([({to_standard(l) for l in f["gold_labels"]},
                                 {to_standard(l) for l in f["predicted_labels"]}) for f in finals])
    env_tp = sum(f["gold_is_environmental"] and f["pred_is_environmental"] for f in finals)
    env_fp = sum(not f["gold_is_environmental"] and f["pred_is_environmental"] for f in finals)
    env_fn = sum(f["gold_is_environmental"] and not f["pred_is_environmental"] for f in finals)

    issues = Counter(i.split(":")[0] for f in finals for i in f["validation_issues"])

    # So sánh với baseline TF-IDF + LR trên CÙNG tập sample
    baseline = None
    if F_BASELINE.exists():
        base = {b["sample_id"]: b for b in read_jsonl(F_BASELINE)}
        pairs = [(set(f["gold_labels"]), set(base[f["sample_id"]]["predicted_labels"])) for f in finals
                 if f["sample_id"] in base]
        b_disc, _ = multilabel_scores(pairs)
        b_std, _ = multilabel_scores([({to_standard(l) for l in g}, {to_standard(l) for l in p}) for g, p in pairs])
        btp = sum(f["gold_is_environmental"] and base[f["sample_id"]]["pred_is_environmental"] for f in finals)
        bfp = sum(not f["gold_is_environmental"] and base[f["sample_id"]]["pred_is_environmental"] for f in finals)
        bfn = sum(f["gold_is_environmental"] and not base[f["sample_id"]]["pred_is_environmental"] for f in finals)
        baseline = {"classification_disclosure": b_disc, "classification_standard": b_std,
                    "environmental_detection": dict(zip(["P", "R", "F1"], prf(btp, bfp, bfn)))}
    metrics = {
        "n_samples": len(finals),
        "n_with_gold_disclosure": len(with_gold),
        "retrieval": retrieval,
        "retrieval_ceiling_note": "Recall@k là trần của recall phân loại: LLM không chọn được nhãn ngoài candidate",
        "classification_disclosure": disc,
        "classification_standard": std,
        "environmental_detection": dict(zip(["P", "R", "F1"], prf(env_tp, env_fp, env_fn))),
        "abstain_rate": round(sum(f["abstain"] for f in finals) / max(len(finals), 1), 4),
        "n_uncertain_labels": sum(len(f["uncertain_labels"]) for f in finals),
        "validation_issues": issues,
        "n_llm_calls": sum(f["source"] == "llm" for f in finals),
        "n_prefiltered": sum(f["source"] == "prefilter" for f in finals),
        "baseline_tfidf_lr_same_samples": baseline,
    }
    write_json(F_METRICS, metrics)

    with open(F_PER_LABEL, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gri_code", "TP", "FP", "FN", "precision", "recall", "f1", "support"])
        for l, (tp, fp, fn) in sorted(per.items()):
            w.writerow([l, tp, fp, fn, *prf(tp, fp, fn), tp + fn])

    # Phân tích lỗi: lỗi nằm ở tầng nào?
    with open(F_ERRORS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "error_type", "gri_code", "gold_labels", "predicted_labels", "candidate_labels",
                    "uncertain_labels", "target_text"])
        for r in finals:
            for l in r["FN"]:
                kind = "prefilter_miss" if r["source"] == "prefilter" else \
                       "retrieval_miss" if l not in r["candidate_labels"] else \
                       "llm_uncertain" if l in r["uncertain_labels"] else "llm_miss"
                w.writerow([r["sample_id"], kind, l, r["gold_labels"], r["predicted_labels"], r["candidate_labels"],
                            r["uncertain_labels"], r["target_text"][:300]])
            for l in r["FP"]:
                w.writerow([r["sample_id"], "false_positive", l, r["gold_labels"], r["predicted_labels"],
                            r["candidate_labels"], r["uncertain_labels"], r["target_text"][:300]])

    for k in ["retrieval", "classification_disclosure", "classification_standard", "environmental_detection",
              "abstain_rate", "validation_issues"]:
        print(f"{k}: {metrics[k]}")


if __name__ == "__main__":
    main()

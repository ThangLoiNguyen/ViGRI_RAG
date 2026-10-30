"""Tổng hợp mức báo cáo: báo cáo × disclosure (đầu ra cuối cùng cho người dùng).

Một báo cáo "có công bố" disclosure X nếu có ít nhất --min-blocks đoạn được dự đoán X.
Mỗi ô kèm bằng chứng (trang + câu trích nguyên văn) để kiểm tra lại trong PDF.
Có so sánh với gold ở mức báo cáo (P/R/F1) cho cả RAG+LLM và baseline.

Dùng:
  python -m vigri.d5_report
"""
import argparse
import json
from collections import defaultdict

import pandas as pd

from vigri.common import F_FINAL, F_STANDARDS, OUT, read_jsonl, write_json
from vigri.evaluate import prf

F_BASELINE = OUT / "baseline_predictions.jsonl"


def aggregate(rows, pred_key, min_blocks):
    """rows: list dict có document_id, page, sample_id, gold_labels, <pred_key>, evidence."""
    pred, gold = defaultdict(list), defaultdict(list)
    for r in rows:
        for l in r[pred_key]:
            pred[(r["document_id"], l)].append(r)
        for l in r["gold_labels"]:
            gold[(r["document_id"], l)].append(r)
    return pred, gold


def report_level(pred, gold, docs, labels, min_blocks):
    tp = fp = fn = 0
    for d in docs:
        for l in labels:
            p, g = len(pred.get((d, l), [])) >= min_blocks, bool(gold.get((d, l)))
            tp += p and g
            fp += p and not g
            fn += g and not p
    return dict(zip(["P", "R", "F1"], prf(tp, fp, fn))) | {"TP": tp, "FP": fp, "FN": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-blocks", type=int, default=1)
    a = ap.parse_args()

    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    title = {s["gri_code"]: s["title_vi"] for s in standards}
    labels = [s["gri_code"] for s in standards]
    finals = read_jsonl(F_FINAL)
    docs = sorted({r["document_id"] for r in finals})

    pred, gold = aggregate(finals, "predicted_labels", a.min_blocks)
    detail = []
    for d in docs:
        for l in labels:
            ev_rows = pred.get((d, l), [])
            detail.append({
                "document_id": d, "gri_code": l, "title_vi": title[l],
                "predicted": int(len(ev_rows) >= a.min_blocks), "gold": int(bool(gold.get((d, l)))),
                "n_pred_blocks": len(ev_rows), "n_gold_blocks": len(gold.get((d, l), [])),
                "pages": ", ".join(str(r["page"]) for r in ev_rows[:5]),
                "evidence": " | ".join(f"p{r['page']}: «{r['evidence'].get(l, [''])[0]}»" for r in ev_rows[:3]),
                "sample_ids": ", ".join(r["sample_id"] for r in ev_rows[:5]),
            })
    df = pd.DataFrame(detail)
    metrics = {"rag_llm": report_level(pred, gold, docs, labels, a.min_blocks)}

    if F_BASELINE.exists():
        base = {p["sample_id"]: p for p in read_jsonl(F_BASELINE)}
        brows = [{**r, "baseline_labels": base[r["sample_id"]]["predicted_labels"]} for r in finals
                 if r["sample_id"] in base]
        bpred, bgold = aggregate(brows, "baseline_labels", a.min_blocks)
        metrics["baseline_tfidf_lr"] = report_level(bpred, bgold, docs, labels, a.min_blocks)
        df["baseline_predicted"] = [int(len(bpred.get((d, l), [])) >= a.min_blocks)
                                    for d, l in zip(df.document_id, df.gri_code)]

    out = OUT / "report_disclosure_matrix.xlsx"
    with pd.ExcelWriter(out) as w:
        df.pivot(index="gri_code", columns="document_id", values="predicted").to_excel(w, sheet_name="predicted")
        df.pivot(index="gri_code", columns="document_id", values="gold").to_excel(w, sheet_name="gold")
        df.to_excel(w, sheet_name="detail", index=False)
    write_json(OUT / "report_metrics.json", {"min_blocks": a.min_blocks, "documents": docs, **metrics})
    print(f"Ma trận {len(labels)} disclosure × {len(docs)} báo cáo -> {out}")
    print("Mức báo cáo:", metrics)


if __name__ == "__main__":
    main()

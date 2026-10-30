"""Cho MỘT sample đi qua toàn bộ luồng và ghi lại từng bước theo mục của tài liệu.

Kết quả: demo/walkthrough_<sample_id>.md (dùng để trình bày với giảng viên).
Cần chạy trước: s1 -> s2 -> s3 -> s4 (cho sample này) -> s5.

Dùng:
  python demo_walkthrough.py --sample-id ACG_2025_00507
"""
import argparse
import json

from vigri.common import (F_FINAL, F_KNOWLEDGE, F_PRED, F_RETRIEVAL, OUT, PROC, ROOT, is_substring, read_jsonl,
                    to_standard)
from vigri.d4_retrieve import TfidfBackend, card_chunks


def js(obj):
    return "```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-id", default="ACG_2025_00507")
    ap.add_argument("--query-type", default="Q2")
    a = ap.parse_args()
    sid = a.sample_id

    s = next(r for r in read_jsonl(PROC / "samples.jsonl") if r["sample_id"] == sid)
    kb = read_jsonl(F_KNOWLEDGE)
    retr = {r["query_type"]: r for r in read_jsonl(F_RETRIEVAL) if r["sample_id"] == sid}
    pred = next((p for p in read_jsonl(F_PRED) if p["sample_id"] == sid), None) if F_PRED.exists() else None
    final = next((f for f in read_jsonl(F_FINAL) if f["sample_id"] == sid), None) if F_FINAL.exists() else None
    if not pred or pred.get("source") != "llm" or not final or not (OUT / "llm_raw" / f"{sid}.json").exists():
        raise SystemExit(f"{sid} chưa có kết quả LLM. Chạy: python -m vigri.d5_classify --sample-ids {sid} "
                         f"rồi python -m vigri.evaluate")
    raw = (OUT / "llm_raw" / f"{sid}.json").read_text(encoding="utf-8")
    prompt = (OUT / "prompts" / f"{sid}.txt").read_text(encoding="utf-8")
    kb_report = json.loads((OUT / "d3_kb_report.json").read_text(encoding="utf-8"))
    rmetrics = json.loads((OUT / "retrieval_metrics.json").read_text(encoding="utf-8"))["by_query_type"]
    gold = s["labels"]
    md = [f"# Ví dụ end-to-end ViGRI-RAG: `{sid}`\n"]

    # ---------- D2
    md.append("## Bước 1 · D2: Gold sample (mục 10, 18)\n")
    md.append(js({k: s[k] for k in ["sample_id", "document_id", "company_id", "report_year", "page",
                                    "section_title", "subsection_title", "content_type", "target_text",
                                    "is_environmental", "labels", "split"]}))
    md.append("\n**Context (mục 18):**\n")
    md.append(js({k: s[k] for k in ["previous_text", "next_text"]}))
    md.append("\n**Annotation & audit (mục 12):**\n")
    md.append(js({"annotations": s["annotations"], "annotation_status": s["annotation_status"],
                  "source_ref": s["source_ref"]}))
    md.append("\n**Kiểm tra evidence của người gán ⊆ target (mục 9.1 áp dụng cho gold):**\n")
    for code, spans in s["evidence"].items():
        for e in spans:
            md.append(f"- {code}: «{e}» → {'✅ có trong target' if is_substring(e, s['target_text']) else '❌ KHÔNG có'}")

    # ---------- D3
    md.append("\n## Bước 2 · D3: Knowledge card (mục 5, 5.1)\n")
    for code in gold:
        card = next(c for c in kb if c["gri_code"] == code and c["knowledge_type"] == "standard")
        md.append(f"**Thẻ normative của nhãn đúng `{code}`:**\n")
        md.append(js(card))
    md.append(f"\nKB hiện có: {dict(kb_report['by_type'])}.")
    md.append("\n**Chống leakage (mục 6, 15):** " + (
        f"sample val/test xuất hiện trong KB = {len(kb_report['leakage_check']['heldout_ids_in_kb'])}; "
        f"thẻ bị loại vì gần trùng test = {len(kb_report['leakage_check']['dropped_near_duplicates'])}. "
        f"`{s['company_id']}` thuộc split `{s['split']}` nên không có thẻ ví dụ nào lấy từ báo cáo này."))

    # ---------- D4
    md.append("\n## Bước 3 · D4: Retriever (mục 4, 4.1, 7, 7.1)\n")
    md.append(f"**Query {a.query_type} có tag (mục 4):**\n")
    md.append("```text\n" + retr[a.query_type]["query"] + "\n```")
    md.append("\n**Ablation Q1/Q2/Q3 trên chính sample này (mục 4.1):**\n")
    md.append("| Query | Nội dung | Top-5 (★ = nhãn đúng) |\n|---|---|---|")
    desc = {"Q1": "target", "Q2": "section + target", "Q3": "section + previous + target + next"}
    for qt in ["Q1", "Q2", "Q3"]:
        top = ", ".join(f"{'★' if c['gri_code'] in gold else ''}{c['gri_code']} ({c['retrieval_score']:.3f})"
                        for c in retr[qt]["candidates"])
        md.append(f"| {qt} | {desc[qt]} | {top} |")
    md.append("\n**Trên toàn bộ tập test (n = %d sample có nhãn disclosure):**\n" % rmetrics["Q1"]["n_eval"])
    md.append("| Query | Recall@1 | Recall@3 | Recall@5 | MRR |\n|---|---|---|---|---|")
    for qt, m in rmetrics.items():
        md.append(f"| {qt} | {m['Recall@1']} | {m['Recall@3']} | {m['Recall@5']} | {m['MRR']} |")

    md.append(f"\n**Mục 7.1: điểm chunk → điểm nhãn, S(g) = max sim(query, d) ({a.query_type}):**\n")
    chunks = [c for card in kb for c in card_chunks(card)]
    sims = TfidfBackend().fit([c[3] for c in chunks]).score([retr[a.query_type]["query"]])[0]
    md.append("| Nhãn | definition | requirements | inclusion_cues | → S(g) |\n|---|---|---|---|---|")
    for c in retr[a.query_type]["candidates"]:
        row = {ct: sc for (kid, code, ct, _), sc in zip(chunks, sims) if code == c["gri_code"]}
        md.append(f"| {c['gri_code']} | {row.get('definition', 0):.3f} | {row.get('requirements', 0):.3f} | "
                  f"{row.get('inclusion_cues', 0):.3f} | **{max(row.values()):.3f}** |")
    md.append("\n**Retriever output (mục 7):**\n")
    md.append(js({k: retr[a.query_type][k] for k in ["sample_id", "query_type", "top_k", "candidates"]}))

    # ---------- D5
    md.append("\n## Bước 4 · D5: LLM (mục 8, 9)\n")
    md.append("**Prompt candidate-constrained gửi cho LLM (mục 8):**\n")
    md.append("```text\n" + prompt + "\n```")
    md.append("\n**Output thô của LLM (mục 9):**\n")
    md.append("```json\n" + raw.strip() + "\n```")
    md.append("\n**Hậu kiểm tự động:**\n")
    md.append(f"- Mọi code ∈ candidates (mục 8): "
              f"{'✅' if not any(i.startswith('out_of_candidates') for i in pred['validation_issues']) else '❌'}")
    for l in pred["predicted_labels"]:
        for e in l["evidence"]:
            md.append(f"- Evidence {l['gri_code']} «{e}» ⊆ target (mục 9.1): ✅")
        for e in l.get("invalid_evidence", []):
            md.append(f"- Evidence {l['gri_code']} «{e}» ⊆ target (mục 9.1): ❌ bị loại")
    md.append(f"- Decision (mục 9.2): " + ", ".join(f"{l['gri_code']} = {l['decision']}" for l in pred["predicted_labels"]))
    md.append(f"- Abstain (mục 9.3): {pred['abstain']}")
    md.append(f"- Vi phạm: {pred['validation_issues'] or 'không có'}")

    # ---------- Đánh giá
    md.append("\n## Bước 5 · Final record & chấm điểm (mục 10, 16)\n")
    md.append(js({k: final[k] for k in ["sample_id", "document_id", "page", "target_text", "gold_labels",
                                        "retrieved_labels", "predicted_labels", "uncertain_labels", "evidence",
                                        "abstain"]}))
    md.append(f"\n**Evaluation:** Gold = {set(final['gold_labels']) or '∅'}; "
              f"Prediction = {set(final['predicted_labels']) or '∅'}; "
              f"TP = {len(final['TP'])} {final['TP']}, FP = {len(final['FP'])} {final['FP']}, "
              f"FN = {len(final['FN'])} {final['FN']}.")
    md.append(f"\nỞ mức Standard: Gold = {sorted({to_standard(l) for l in final['gold_labels']})}, "
              f"Prediction = {sorted({to_standard(l) for l in final['predicted_labels']})}.")
    for l in final["FN"]:
        where = "retriever bỏ sót" if l not in final["retrieved_labels"] else \
                "LLM để UNCERTAIN" if l in final["uncertain_labels"] else "LLM nói NO"
        md.append(f"\n- Lỗi FN `{l}`: nằm trong top-k = {l in final['retrieved_labels']} → **{where}**.")

    md.append("\n## Bước 6 · Ánh xạ sang công thức mục 17\n")
    md.append("| Ký hiệu | Ý nghĩa | Giá trị của sample này |\n|---|---|---|")
    md.append(f"| t_i | target | “{s['target_text'][:80]}…” |")
    md.append(f"| c_i | context | section “{s['section_title']} > {s['subsection_title']}”, previous, next |")
    md.append(f"| m_i | metadata | {s['document_id']}, trang {s['page']}, {s['content_type']} |")
    md.append(f"| Y_i ⊆ G | gold | {gold} ⊆ 32 disclosure GRI 301–308 |")
    md.append(f"| C_i^k = R(x_i, G) | top-{len(final['retrieved_labels'])} | {final['retrieved_labels']} |")
    md.append(f"| Ŷ_i | dự đoán | {final['predicted_labels']} |")
    md.append(f"| E_i | evidence | {final['evidence']} |")
    md.append(f"| A_i | abstain/uncertain | abstain = {final['abstain']}, uncertain = {final['uncertain_labels']} |")

    out = ROOT / "demo" / f"walkthrough_{sid}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()

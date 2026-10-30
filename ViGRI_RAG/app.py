"""Giao diện demo ViGRI-RAG.

  streamlit run app.py

Tab 1: cho một đoạn văn (có sẵn trong tập test hoặc tự nhập) đi qua từng bước D2 -> D5.
Tab 2-5: kết quả đánh giá, ma trận báo cáo × disclosure, gán nhãn AI, dữ liệu.
"""
import hashlib
import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from vigri.common import (F_ERRORS, F_FINAL, F_KNOWLEDGE, F_METRICS, F_PER_LABEL, F_RETRIEVAL, F_STANDARDS, OUT, PROC,
                          is_substring, norm_text, read_jsonl)
from vigri.d4_retrieve import TfidfBackend, build_query, card_chunks
from vigri.d5_classify import build_prompt, classify_one, load_kb
from vigri.llm import ManualPending, available_backends

BLUE, ORANGE = "#2a78d6", "#eb6834"
st.set_page_config(page_title="ViGRI-RAG demo", page_icon="🌿", layout="wide")


# ---------------------------------------------------------------- dữ liệu
def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def load_samples():
    f = PROC / "test.jsonl"
    return read_jsonl(f) if f.exists() else []


@st.cache_data
def load_retrieval():
    return {(r["sample_id"], r["query_type"]): r for r in read_jsonl(F_RETRIEVAL)} if F_RETRIEVAL.exists() else {}


@st.cache_resource
def retriever():
    kb = read_jsonl(F_KNOWLEDGE)
    chunks = [c for card in kb for c in card_chunks(card)]
    return TfidfBackend().fit([c[3] for c in chunks]), chunks


def retrieve_live(record, qtype, k=5):
    backend, chunks = retriever()
    q = build_query(record, qtype)
    sims = backend.score([q])[0]
    best, per_chunk = {}, {}
    for (kid, code, ctype, _), s in zip(chunks, sims):
        per_chunk.setdefault(code, {})[ctype] = float(s)
        if code not in best or s > best[code][0]:
            best[code] = (float(s), kid, ctype)
    ranked = sorted(best.items(), key=lambda x: -x[1][0])[:k]
    cands = [{"rank": i + 1, "gri_code": c, "retrieval_score": round(s, 4), "knowledge_id": kid, "matched_chunk": ct}
             for i, (c, (s, kid, ct)) in enumerate(ranked)]
    return q, cands, per_chunk


def highlight(text, spans):
    """Tô vàng evidence trong target (kiểm tra trực quan evidence ⊆ target)."""
    out = html.escape(text)
    for s in sorted(spans, key=len, reverse=True):
        esc = html.escape(s)
        if esc in out:
            out = out.replace(esc, f"<mark>{esc}</mark>")
    return out


def bar(df, x, y, title, color=BLUE, domain=(0, 1)):
    return alt.Chart(df, title=title).mark_bar(color=color, cornerRadiusEnd=4, size=26).encode(
        x=alt.X(f"{x}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", scale=alt.Scale(domain=domain), title=None),
        tooltip=[x, alt.Tooltip(f"{y}:Q", format=".3f")])


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🌿 ViGRI-RAG")
st.sidebar.caption("Nhận diện công bố môi trường GRI 301–308 trong báo cáo thường niên tiếng Việt")
backends = available_backends()
backend = st.sidebar.selectbox("LLM backend", backends, index=backends.index("claude-cli") if "claude-cli" in backends
                               else backends.index("ollama") if "ollama" in backends else 0)
model = st.sidebar.text_input("Model (để trống = mặc định)", value="qwen2.5:7b" if backend == "ollama" else "")
qtype = st.sidebar.radio("Kiểu query cho retriever (mục 4.1)", ["Q2", "Q1", "Q3"], horizontal=True)
st.sidebar.markdown("""
**Luồng**
1. D1 · PDF → block
2. D2 · Excel → JSONL
3. D3 · Thẻ kiến thức GRI
4. D4 · Retriever top-k
5. D5 · LLM + hậu kiểm
6. Đánh giá · báo cáo × disclosure
""")

tab_run, tab_eval, tab_report, tab_ann, tab_data = st.tabs(
    ["🔎 Chạy luồng", "📊 Đánh giá", "🗂️ Báo cáo × Disclosure", "🏷️ Gán nhãn AI", "📁 Dữ liệu"])

# ---------------------------------------------------------------- tab 1
with tab_run:
    samples = load_samples()
    by_id = {r["sample_id"]: r for r in samples}
    mode = st.radio("Nguồn đoạn văn", ["Mẫu trong tập test", "Tự nhập đoạn văn"], horizontal=True)

    if mode == "Mẫu trong tập test" and samples:
        env_first = sorted(samples, key=lambda r: (not r["labels"], r["sample_id"]))
        sid = st.selectbox("Chọn sample", [r["sample_id"] for r in env_first],
                           index=[r["sample_id"] for r in env_first].index("ACG_2025_00507")
                           if "ACG_2025_00507" in by_id else 0,
                           format_func=lambda s: f"{s} · {', '.join(by_id[s]['labels']) or '—'} · "
                                                 f"{by_id[s]['target_text'][:70]}…")
        record = by_id[sid]
    else:
        c1, c2 = st.columns(2)
        section = c1.text_input("Section", "Quản lý năng lượng")
        subsection = c2.text_input("Subsection", "")
        prev = st.text_area("PREVIOUS (câu trước)", "", height=70)
        target = st.text_area("TARGET (đoạn cần phân loại)",
                              "Trong năm 2025, tổng lượng điện tiêu thụ của Công ty đạt 18,2 triệu kWh, giảm 8,4% so với "
                              "năm trước nhờ thay thế toàn bộ đèn chiếu sáng nhà xưởng bằng đèn LED và lắp biến tần.",
                              height=110)
        nxt = st.text_area("NEXT (câu sau)", "", height=70)
        h = hashlib.md5(f"{section}|{subsection}|{prev}|{target}|{nxt}".encode()).hexdigest()[:10]
        record = {"sample_id": f"USER_{h}", "document_id": "USER_INPUT", "page": None, "content_type": "paragraph",
                  "section_title": section, "subsection_title": subsection, "previous_text": prev,
                  "target_text": target, "next_text": nxt, "labels": [], "is_environmental": None}

    if record:
        st.subheader("Bước 1 · D2 · Bản ghi đầu vào (mục 10, 18)")
        st.json({k: record.get(k) for k in ["sample_id", "document_id", "page", "section_title", "subsection_title",
                                            "content_type", "target_text", "labels"]}, expanded=False)

        st.subheader("Bước 2 · D4 · Retriever (mục 4, 7, 7.1)")
        stored = load_retrieval().get((record["sample_id"], qtype))
        q, cands_live, per_chunk = retrieve_live(record, qtype)
        cands = stored["candidates"] if stored else cands_live
        cq, cr = st.columns([1, 1])
        cq.markdown(f"**Query {qtype} (có tag)**")
        cq.code(q, language="text", wrap_lines=True)
        gold = set(record.get("labels") or [])
        table = pd.DataFrame([{
            "Hạng": c["rank"], "Nhãn": ("★ " if c["gri_code"] in gold else "") + c["gri_code"],
            "definition": per_chunk.get(c["gri_code"], {}).get("definition", 0),
            "requirements": per_chunk.get(c["gri_code"], {}).get("requirements", 0),
            "inclusion_cues": per_chunk.get(c["gri_code"], {}).get("inclusion_cues", 0),
            "S(g) = max": c["retrieval_score"]} for c in cands])
        cr.markdown("**Top-k candidate · điểm chunk → điểm nhãn** (★ = nhãn đúng)")
        cr.dataframe(table.style.format(precision=3), hide_index=True, use_container_width=True)
        if gold:
            hit = gold & {c["gri_code"] for c in cands}
            cr.caption(f"Recall@{len(cands)} của sample này: {len(hit)}/{len(gold)}")

        st.subheader("Bước 3 · D3 · Thẻ kiến thức của các candidate (mục 5)")
        kb = load_kb()
        with st.expander("Xem thẻ"):
            for c in cands:
                card = kb[0][c["gri_code"]]
                st.markdown(f"**{card['gri_code']} · {card['title_vi']}**  \n{card['description']}  \n"
                            f"🟢 *Nên gán khi:* {', '.join(card['inclusion_cues'])}  \n"
                            f"🔴 *Không gán khi:* {'; '.join(card['exclusion_notes']) or '—'}")

        st.subheader("Bước 4 · D5 · LLM (mục 8, 9)")
        with st.expander("Prompt candidate-constrained gửi cho LLM"):
            st.code(build_prompt(record, cands, *kb), language="text", wrap_lines=True)
        cached = (OUT / "llm_raw" / f"{record['sample_id']}.json").exists()
        go = st.button("▶ Chạy LLM" + (" (đã có kết quả cache)" if cached else f" bằng {backend}"), type="primary")
        if go or cached:
            try:
                with st.spinner("LLM đang phân loại…"):
                    res = classify_one(record, cands, kb, backend, model or None)
            except ManualPending as e:
                st.warning(f"Backend manual: dán prompt vào chatbot, lưu JSON trả lời vào "
                           f"outputs/llm_raw/{record['sample_id']}.json rồi bấm lại. (Prompt: {e})")
                res = None
            except Exception as e:
                st.error(f"Lỗi gọi LLM: {e}")
                res = None
            if res:
                c1, c2 = st.columns([1, 1])
                c1.markdown("**Output thô của LLM**")
                c1.code((OUT / "llm_raw" / f"{record['sample_id']}.json").read_text(encoding="utf-8"), language="json", wrap_lines=True)
                c2.markdown("**Hậu kiểm tự động**")
                checks = [("Mọi nhãn ∈ candidate (mục 8)",
                           not any(i.startswith("out_of_candidates") for i in res["validation_issues"]))]
                for l in res["predicted_labels"]:
                    for e in l["evidence"]:
                        checks.append((f"Evidence {l['gri_code']} ⊆ target (mục 9.1)", True))
                    for e in l.get("invalid_evidence", []):
                        checks.append((f"Evidence {l['gri_code']} «{e[:40]}…» ⊆ target", False))
                for name, ok in checks:
                    c2.markdown(f"{'✅' if ok else '❌'} {name}")
                c2.markdown("**Quyết định (mục 9.2):** " + (", ".join(
                    f"`{l['gri_code']}` = **{l['decision']}**" for l in res["predicted_labels"]) or "—"))
                c2.markdown(f"**Abstain (mục 9.3):** {res['abstain']}")
                spans = [e for l in res["predicted_labels"] if l["decision"] == "YES" for e in l["evidence"]]
                st.markdown("**TARGET với evidence được tô sáng**")
                st.markdown(f"<div style='padding:12px;border:1px solid #ccc;border-radius:8px;line-height:1.7'>"
                            f"{highlight(record['target_text'], spans)}</div>", unsafe_allow_html=True)

                st.subheader("Bước 5 · Kết quả & chấm điểm (mục 10, 16)")
                pred = set(res["final_labels"])
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Dự đoán", ", ".join(sorted(pred)) or "∅")
                m2.metric("Gold", ", ".join(sorted(gold)) or ("∅" if record.get("is_environmental") is not None
                                                              else "chưa có"))
                if record.get("is_environmental") is not None:
                    m3.metric("TP / FP / FN", f"{len(gold & pred)} / {len(pred - gold)} / {len(gold - pred)}")
                    m4.metric("Mức Standard khớp?",
                              "✅" if {g.split('-')[0] for g in gold} == {p.split('-')[0] for p in pred} else "❌")

# ---------------------------------------------------------------- tab 2
with tab_eval:
    metrics, rmet = load_json(F_METRICS), load_json(OUT / "retrieval_metrics.json")
    if not metrics:
        st.info("Chưa có kết quả. Chạy: python run_pipeline.py")
    else:
        st.caption(f"{metrics['n_samples']} sample test · {metrics.get('n_llm_calls', '?')} gọi LLM · "
                   f"{metrics.get('n_prefiltered', 0)} được tầng A lọc bỏ")
        c = st.columns(4)
        d = metrics["classification_disclosure"]
        c[0].metric("Disclosure micro-F1", f"{d['micro_F1']:.3f}", help=f"P {d['micro_P']:.3f} · R {d['micro_R']:.3f}")
        c[1].metric("Standard micro-F1", f"{metrics['classification_standard']['micro_F1']:.3f}")
        c[2].metric("Phát hiện môi trường F1", f"{metrics['environmental_detection']['F1']:.3f}")
        c[3].metric("Retriever Recall@5", f"{metrics['retrieval']['Recall@5']:.3f}")

        left, right = st.columns(2)
        if rmet:
            rq = pd.DataFrame([{"Query": k, **v} for k, v in rmet["by_query_type"].items()])
            left.altair_chart(bar(rq, "Query", "Recall@5", f"Ablation mục 4.1 · Recall@5 ({rmet['backend']})"),
                              use_container_width=True)
            left.dataframe(rq.drop(columns="n_eval"), hide_index=True, use_container_width=True)
        base = metrics.get("baseline_tfidf_lr_same_samples")
        if base:
            rows = []
            for sysname, m in [("RAG + LLM", metrics), ("TF-IDF + LR", base)]:
                for lvl, key in [("Disclosure", "classification_disclosure"), ("Standard", "classification_standard")]:
                    rows.append({"Hệ thống": sysname, "Mức": lvl, "micro-F1": m[key]["micro_F1"],
                                 "P": m[key]["micro_P"], "R": m[key]["micro_R"]})
                rows.append({"Hệ thống": sysname, "Mức": "Môi trường (tầng A)",
                             "micro-F1": m["environmental_detection"]["F1"],
                             "P": m["environmental_detection"]["P"], "R": m["environmental_detection"]["R"]})
            cmp = pd.DataFrame(rows)
            chart = alt.Chart(cmp, title="RAG + LLM so với baseline (F1)").mark_bar(cornerRadiusEnd=4, size=18).encode(
                x=alt.X("Hệ thống:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y("micro-F1:Q", scale=alt.Scale(domain=(0, 1)), title=None),
                color=alt.Color("Hệ thống:N", scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(orient="top")),
                column=alt.Column("Mức:N", title=None),
                tooltip=["Hệ thống", "Mức", alt.Tooltip("micro-F1:Q", format=".3f"), alt.Tooltip("P:Q", format=".3f"),
                         alt.Tooltip("R:Q", format=".3f")])
            right.altair_chart(chart)
            right.dataframe(cmp.style.format(precision=3), hide_index=True, use_container_width=True)

        st.markdown("#### Theo từng disclosure")
        if F_PER_LABEL.exists():
            pl = pd.read_csv(F_PER_LABEL)
            st.altair_chart(bar(pl, "gri_code", "f1", "F1 theo disclosure"), use_container_width=True)
            st.dataframe(pl, hide_index=True, use_container_width=True)
        st.markdown("#### Lỗi nằm ở tầng nào?")
        if F_ERRORS.exists():
            err = pd.read_csv(F_ERRORS)
            st.caption("prefilter_miss: tầng A lọc nhầm · retrieval_miss: nhãn đúng không vào top-k · "
                       "llm_uncertain / llm_miss: LLM không chọn · false_positive: chọn thừa")
            ec = err["error_type"].value_counts().rename_axis("Loại lỗi").reset_index(name="Số lượng")
            st.altair_chart(bar(ec, "Loại lỗi", "Số lượng", "Phân bố lỗi", domain=(0, int(ec["Số lượng"].max()) + 1)),
                            use_container_width=True)
            st.dataframe(err, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- tab 3
with tab_report:
    rm, f = load_json(OUT / "report_metrics.json"), OUT / "report_disclosure_matrix.xlsx"
    if not f.exists():
        st.info("Chưa có ma trận. Chạy: python -m vigri.d5_report")
    else:
        detail = pd.read_excel(f, sheet_name="detail")
        st.caption("Mỗi ô: báo cáo có công bố disclosure đó không · ✅ đúng · ⚠️ dự đoán thừa · ❌ bỏ sót · · không có")
        c = st.columns(len(rm) - 2 if rm else 1)
        for i, (k, v) in enumerate((kv for kv in rm.items() if isinstance(kv[1], dict) and "F1" in kv[1])):
            c[i].metric(f"Mức báo cáo · {k}", f"F1 {v['F1']:.3f}", help=f"P {v['P']} · R {v['R']}")

        def cell(p, g):
            return "✅" if p and g else "⚠️" if p else "❌" if g else "·"
        detail["Kết quả"] = [cell(p, g) for p, g in zip(detail.predicted, detail.gold)]
        st.dataframe(detail[["gri_code", "title_vi", "Kết quả", "n_pred_blocks", "n_gold_blocks", "pages",
                             "evidence"] + (["document_id"] if detail.document_id.nunique() > 1 else [])],
                     hide_index=True, use_container_width=True, height=600)

# ---------------------------------------------------------------- tab 4
with tab_ann:
    reps = sorted(OUT.glob("annotate_report_*.json"))
    if not reps:
        st.info("Chưa chạy gán nhãn AI. Chạy: python -m vigri.annotate_ai <file.xlsx> --annotators ...")
    for rp in reps:
        r = load_json(rp)
        st.markdown(f"#### {rp.stem.replace('annotate_report_', '')} · sheet `{r['sheet']}`")
        c = st.columns(4)
        c[0].metric("Số dòng", r["n_rows"])
        c[1].metric("AI đồng ý", r["agreement"].get("đồng ý", 0))
        c[2].metric("Cần người xem", r["needs_human_review"])
        if "env_agreement_with_A00" in r:
            c[3].metric("AI khớp người (môi trường?)", f"{r['env_agreement_with_A00']:.1%}")
        st.caption("AI: " + ", ".join(r["annotators"]) + (" · nhãn đa số AI so với A00: " +
                   str(r.get("ai_majority_vs_A00")) if r.get("ai_majority_vs_A00") else ""))
        xl = sorted((OUT / "annotation").glob("*_label.xlsx")) + sorted(PROC.parent.glob("raw/*_label.xlsx"))
        for x in xl:
            if r["sheet"] in pd.ExcelFile(x).sheet_names:
                df = pd.read_excel(x, sheet_name=r["sheet"])
                rev = df[df["needs_human_review"] == True]  # noqa: E712
                idcol = "sample_id" if "sample_id" in df else "block_id"
                txt = "target_text" if "target_text" in df else "text"
                cols = [idcol, txt] + [c for c in df if c.startswith("AI") and c.endswith("_labels")] + \
                       [c for c in ["labels (A00)", "ai_majority_labels", "gri_description"] if c in df]
                st.markdown(f"**{len(rev)} dòng cần người xử lý** (AI lệch nhau hoặc lệch với A00)")
                st.dataframe(rev[cols], hide_index=True, use_container_width=True, height=400)
                break

# ---------------------------------------------------------------- tab 5
with tab_data:
    d2, d3, aug = load_json(OUT / "d2_validation_report.json"), load_json(OUT / "d3_kb_report.json"), \
        load_json(OUT / "augment_report.json")
    if d2:
        c = st.columns(4)
        c[0].metric("Tổng sample", d2["n_samples"])
        c[1].metric("Thật / tăng cường", f"{d2['n_real']} / {d2['n_synthetic']}")
        c[2].metric("Có nhãn disclosure", d2["n_with_disclosure"])
        c[3].metric("Cảnh báo kiểm tra", sum(d2["issues_by_type"].values()))
        st.markdown(f"**Chia tập theo công ty (mục 15):** {d2['split']} · kích thước {d2['split_sizes']}")
        rows = [{"split": s, "gri_code": l, "n": n} for s, lst in d2["label_counts_by_split"].items() for l, n in lst]
        if rows:
            lc = pd.DataFrame(rows).pivot_table(index="gri_code", columns="split", values="n", fill_value=0)
            st.markdown("**Số mẫu mỗi disclosure theo split** (train gồm cả dữ liệu tăng cường)")
            st.dataframe(lc, use_container_width=True)
    if d3:
        st.markdown(f"**Knowledge base (mục 5):** {d3['by_type']} · kiểm tra leakage: "
                    f"{len(d3['leakage_check']['heldout_ids_in_kb'])} mẫu test trong KB, "
                    f"{len(d3['leakage_check']['dropped_near_duplicates'])} thẻ gần trùng bị loại")
    if aug:
        st.markdown(f"**Dữ liệu tăng cường:** {aug['n_records']} mẫu · {aug['by_kind']} · bị loại {aug['dropped']}")

"""Giao diện demo ViGRI-RAG.

  streamlit run app.py

Tab 1: cho một đoạn văn (có sẵn trong tập test hoặc tự nhập) đi qua từng bước D2 -> D5.
Tab 2-4: kết quả đánh giá, ma trận báo cáo × disclosure, dữ liệu.
"""
import hashlib
import html
import io
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from vigri.common import (F_ERRORS, F_FINAL, F_KNOWLEDGE, F_METRICS, F_PER_LABEL, F_RETRIEVAL, F_STANDARDS, OUT, PROC,
                          is_substring, norm_text, read_jsonl)
from vigri.d4_retrieve import TfidfBackend, build_query, card_chunks
from vigri.d5_classify import build_prompt, classify_one, fuse_candidates, load_baseline_scores, load_kb
from vigri.label_excel import filter_blocks, label_block, prepare_knowledge, read_blocks, split_blocks
from vigri.llm import ManualPending, available_backends, cache_valid, check_ollama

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


def show_bar(container, df, x, y, title, color=BLUE, domain=(0, 1)):
    """Vẽ biểu đồ cột; bỏ qua nếu không có dữ liệu (tránh lỗi NaN khi file kết quả rỗng)."""
    if df is None or df.empty or df[y].dropna().empty:
        container.caption(f"{title}: chưa có dữ liệu.")
        return
    container.altair_chart(bar(df, x, y, title, color, domain), width="stretch")


def bar(df, x, y, title, color=BLUE, domain=(0, 1)):
    return alt.Chart(df, title=title).mark_bar(color=color, cornerRadiusEnd=4, size=26).encode(
        x=alt.X(f"{x}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", scale=alt.Scale(domain=domain), title=None),
        tooltip=[x, alt.Tooltip(f"{y}:Q", format=".3f")])


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🌿 ViGRI-RAG")
st.sidebar.caption("Nhận diện công bố môi trường GRI 301–308 trong báo cáo thường niên tiếng Việt")
detected = available_backends()
backends = ["ollama", "openai", "anthropic", "claude-cli", "manual"]
default = next((b for b in ["ollama", "claude-cli", "openai", "anthropic"] if b in detected), "manual")
backend = st.sidebar.selectbox("LLM backend", backends, index=backends.index(default),
                               help="ollama: cần mở ứng dụng Ollama trước. openai/anthropic: cần API key.")
if backend not in detected:
    st.sidebar.warning(f"Chưa phát hiện {backend} đang chạy" + (" (mở ứng dụng Ollama)" if backend == "ollama" else ""))
model = st.sidebar.text_input("Model (để trống = mặc định)", value="qwen2.5:7b" if backend == "ollama" else "")
qtype = st.sidebar.radio("Kiểu query cho retriever (mục 4.1)", ["Q1", "Q2", "Q3"], horizontal=True)
n_fuse = st.sidebar.slider("Thêm tối đa n nhãn từ baseline vào candidate", 0, 5, 3,
                           help="0 = chỉ dùng retriever. Baseline TF-IDF + LR học từ nhãn TRAIN của nhóm.")
st.sidebar.markdown("""
**Luồng (mục 4 → 17)**
1. Input chuẩn hóa có tag (mục 4)
2. D3 · Thẻ kiến thức GRI (mục 5, 6)
3. D4 · Retriever top-k (mục 7)
4. D5 · LLM + hậu kiểm (mục 8, 9)
5. Đánh giá · báo cáo × disclosure (mục 10, 16)
""")

tab_file, tab_run, tab_eval, tab_report, tab_data = st.tabs(
    ["📄 Gán nhãn cả file", "🔎 Chạy luồng", "📊 Đánh giá", "🗂️ Báo cáo × Disclosure", "📁 Dữ liệu"])

# ---------------------------------------------------------------- tab 0: gán nhãn cả file Excel theo câu
LEVEL_STYLE = {  # nền sáng + chữ đen để đọc được ở cả giao diện sáng và tối
    "DISCLOSURE": ("#c6f6d5", "Mã GRI cụ thể"),
    "STANDARD": ("#bee3f8", "Chỉ nhánh GRI"),
    "ENV": ("#e2e8f0", "Môi trường chung"),
}


@st.cache_resource(show_spinner="Đang dựng kiến thức từ dữ liệu đã gán nhãn…")
def knowledge(exclude, samples_mtime):
    return prepare_knowledge(exclude)


def sentence_html(rows):
    parts = []
    for r in rows:
        text = html.escape(r["text"])
        style = LEVEL_STYLE.get(r["label_level"])
        if not style:
            parts.append(f"<span style='opacity:0.75'>{text}</span>")
            continue
        tag = r["gri_disclosure"] or r["gri_standard"] or "ENV"
        warn = " ⚠" if r["needs_review"] else ""
        parts.append(f"<span style='background:{style[0]};color:#1a202c;padding:1px 3px;border-radius:4px'>{text}"
                     f" <b style='font-size:0.8em'>[{tag}{warn}]</b></span>")
    return "<div style='line-height:1.9'>" + " ".join(parts) + "</div>"


with tab_file:
    st.markdown("Tải lên **file Excel chưa gán nhãn** (đầu ra bước PDF → Excel, có sheet `Blocks`). Model lọc các "
                "block môi trường, chia câu và gán **mỗi câu một nhãn**: mã GRI cụ thể, chỉ nhánh GRI, "
                "môi trường chung hoặc không liên quan.")
    up = st.file_uploader("File Excel", type=["xlsx"], label_visibility="collapsed")
    o1, o2, o3 = st.columns(3)
    use_llm = o1.toggle("Dùng LLM (chính xác hơn, chậm hơn)", value=True,
                        help="Tắt: chỉ dùng baseline TF-IDF + LR, vài giây là xong.")
    max_blocks = o2.number_input("Số block môi trường tối đa (0 = tất cả)", 0, 5000, 20,
                                 help="Model 7b mất khoảng 30-60 giây mỗi block. Chạy thử với 20 block trước.")
    thr = o3.slider("Ngưỡng lọc block môi trường (p_env)", 0.1, 0.9, 0.3, 0.05)

    if up is not None and st.button("▶ Gán nhãn file", type="primary"):
        err = check_ollama(model or None) if use_llm and backend == "ollama" else None
        if err:
            st.error(err)
        else:
            from vigri.common import F_SAMPLES
            blocks = read_blocks(io.BytesIO(up.getvalue()), up.name)
            try:
                know = knowledge(tuple(sorted({b["document_id"] for b in blocks})),
                                 F_SAMPLES.stat().st_mtime if F_SAMPLES.exists() else 0)
            except FileNotFoundError as e:
                st.error(str(e))
                st.stop()
            except MemoryError:
                st.error("Máy hết RAM khi dựng kiến thức. Hãy đóng bớt trình duyệt/ứng dụng khác, tắt app (Ctrl+C) "
                         "rồi chạy lại `streamlit run app.py`. Xem dung lượng RAM trong Task Manager → Memory.")
                st.stop()
            try:
                kept = filter_blocks(blocks, know, thr)
            except MemoryError:
                st.error("Máy hết RAM. Hãy đóng bớt ứng dụng khác rồi bấm lại.")
                st.stop()
            kept = kept[:max_blocks] if max_blocks else kept
            by_block = split_blocks(kept, know)
            bar_ = st.progress(0.0, text="Đang gán nhãn…")
            rows = []
            cache = OUT / "llm_raw_sentences" / Path(up.name).stem
            for i, b in enumerate(kept, 1):
                try:
                    rows += label_block(b, by_block.get(b["sample_id"], []), know, backend, model or None, use_llm, cache)
                except ManualPending:
                    st.warning("Backend manual không dùng được cho cả file. Chọn ollama hoặc tắt LLM.")
                    break
                bar_.progress(i / max(len(kept), 1), text=f"{i}/{len(kept)} block")
            bar_.empty()
            st.session_state["file_result"] = {
                "name": up.name, "n_blocks": len(blocks), "n_kept": len(kept), "rows": rows,
                "blocks": {b["sample_id"]: {"page": b["page"], "section": b["section_title"],
                                            "p_env": b["_p_env"]} for b in kept},
                "who": f"LLM {model or backend}" if use_llm else "baseline"}

    res = st.session_state.get("file_result")
    if res:
        df = pd.DataFrame(res["rows"])
        st.subheader(f"Kết quả: {res['name']}")
        st.caption(f"Gán bởi {res['who']}. Nhãn là gợi ý của model, các câu ⚠ cần người duyệt.")
        if df.empty:
            st.info("Không có câu nào được gán nhãn.")
        else:
            m = st.columns(5)
            m[0].metric("Block nội dung", res["n_blocks"])
            m[1].metric("Block môi trường", res["n_kept"])
            m[2].metric("Số câu", len(df))
            m[3].metric("Câu có mã GRI", int((df["label_level"] == "DISCLOSURE").sum()))
            m[4].metric("Câu cần duyệt ⚠", int(df["needs_review"].sum()))
            st.markdown(" ".join(f"<span style='background:{c};color:#1a202c;padding:2px 8px;border-radius:4px'>"
                                 f"{name}</span>" for c, name in LEVEL_STYLE.values())
                        + " <span style='opacity:0.75'>không liên quan</span>", unsafe_allow_html=True)

            summ = df[df["label_level"].isin(["DISCLOSURE", "STANDARD"])].assign(
                nhãn=lambda d: d["gri_disclosure"].where(d["gri_disclosure"] != "", d["gri_standard"]))
            if not summ.empty:
                st.markdown("**Các mã GRI tìm thấy**")
                tbl = summ.groupby("nhãn").agg(n=("text", "size"),
                                               trang=("page", lambda x: ", ".join(map(str, sorted(set(x))))),
                                               review=("needs_review", "sum")).reset_index()
                st.dataframe(tbl.rename(columns={"nhãn": "Nhãn", "n": "Số câu", "trang": "Trang",
                                                 "review": "Cần duyệt ⚠"}), hide_index=True, width="stretch")

            f1, f2 = st.columns([1, 2])
            view = f1.radio("Hiển thị", ["Block có mã GRI", "Mọi block môi trường", "Chỉ câu cần duyệt"],
                            horizontal=False)
            codes = sorted(set(summ["nhãn"])) if not summ.empty else []
            pick = f2.multiselect("Lọc theo mã", codes, placeholder="Chọn mã GRI…")
            shown = 0
            for bid, g in df.groupby("block_id", sort=False):
                g_rows = g.to_dict("records")
                has_code = any(r["label_level"] in ("DISCLOSURE", "STANDARD") for r in g_rows)
                if view == "Block có mã GRI" and not has_code:
                    continue
                if view == "Chỉ câu cần duyệt" and not g["needs_review"].any():
                    continue
                if view == "Mọi block môi trường" and (g["label_level"] == "NONE").all():
                    continue
                if pick and not set(pick) & (set(g["gri_disclosure"]) | set(g["gri_standard"])):
                    continue
                meta = res["blocks"].get(bid, {})
                tags = sorted({r["gri_disclosure"] or r["gri_standard"] for r in g_rows
                               if r["label_level"] in ("DISCLOSURE", "STANDARD")})
                with st.container(border=True):
                    st.markdown(f"**{bid}** · trang {meta.get('page')} · {meta.get('section') or '—'}"
                                + (f" · **{', '.join(tags)}**" if tags else ""))
                    st.markdown(sentence_html(g_rows), unsafe_allow_html=True)
                    with st.expander("Chi tiết từng câu"):
                        st.dataframe(g[["text", "label_level", "gri_disclosure", "gri_standard", "confidence",
                                        "reason", "review_reason"]].rename(columns={
                                            "text": "Câu", "label_level": "Mức", "gri_disclosure": "Mã",
                                            "gri_standard": "Nhánh", "confidence": "Tin cậy", "reason": "Lý do",
                                            "review_reason": "Cần duyệt vì"}), hide_index=True, width="stretch")
                shown += 1
            if not shown:
                st.info("Không có block nào khớp bộ lọc.")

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
        retr_cands = stored["candidates"] if stored else cands_live
        base_scores = st.cache_data(load_baseline_scores)().get(record["sample_id"])
        cands = fuse_candidates(retr_cands, base_scores, n_fuse) if n_fuse else \
            [{**c, "source": "retriever"} for c in retr_cands]
        cq, cr = st.columns([1, 1])
        cq.markdown(f"**Query {qtype} (có tag)**")
        cq.code(q, language="text", wrap_lines=True)
        gold = set(record.get("labels") or [])
        table = pd.DataFrame([{
            "Hạng": str(c["rank"]) if c.get("rank") else "—", "Nhãn": ("★ " if c["gri_code"] in gold else "") + c["gri_code"],
            "Nguồn": c.get("source", "retriever"),
            "definition": per_chunk.get(c["gri_code"], {}).get("definition", 0),
            "requirements": per_chunk.get(c["gri_code"], {}).get("requirements", 0),
            "inclusion_cues": per_chunk.get(c["gri_code"], {}).get("inclusion_cues", 0),
            "S(g) = max": c.get("retrieval_score"),
            "Điểm baseline": c.get("baseline_score")} for c in cands])
        cr.markdown("**Candidate = top-k retriever + nhãn baseline** (★ = nhãn đúng)")
        cr.dataframe(table.style.format(precision=3), hide_index=True, width="stretch")
        if gold:
            hit = gold & {c["gri_code"] for c in cands}
            cr.caption(f"Nhãn đúng có trong {len(cands)} candidate: {len(hit)}/{len(gold)}")

        st.subheader("Bước 3 · D3 · Thẻ kiến thức của các candidate (mục 5)")
        kb = load_kb()
        with st.expander("Xem thẻ"):
            for c in cands:
                card = kb["cards"][c["gri_code"]]
                st.markdown(f"**{card['gri_code']} · {card['title_vi']}**  \n{card['description']}  \n"
                            f"🟢 *Nên gán khi:* {', '.join(card['inclusion_cues'])}  \n"
                            f"🔴 *Không gán khi:* {'; '.join(card['exclusion_notes']) or '—'}")

        st.subheader("Bước 4 · D5 · LLM (mục 8, 9)")
        prompt = build_prompt(record, cands, kb)
        with st.expander("Prompt candidate-constrained gửi cho LLM"):
            st.code(prompt, language="text", wrap_lines=True)
        cached = cache_valid(prompt, OUT / "llm_raw" / f"{record['sample_id']}.json")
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
        cand_rec = metrics["retrieval"].get("candidate_recall")
        c[3].metric("Retriever Recall@5", f"{metrics['retrieval']['Recall@5']:.3f}",
                    help=None if cand_rec is None else
                    f"Nhãn đúng có trong candidate (retriever + baseline): {cand_rec:.3f}")

        left, right = st.columns(2)
        if rmet:
            rq = pd.DataFrame([{"Query": k, **v} for k, v in rmet["by_query_type"].items()])
            show_bar(left, rq, "Query", "Recall@5", f"Ablation mục 4.1 · Recall@5 ({rmet['backend']})")
            left.dataframe(rq.drop(columns="n_eval"), hide_index=True, width="stretch")
        base = metrics.get("baseline_tfidf_lr_same_samples")
        if base:
            rows = []
            for sysname, m in [("RAG + LLM", metrics), ("TF-IDF + LR", base)]:
                for lvl, key in [("Disclosure", "classification_disclosure"), ("Standard", "classification_standard")]:
                    rows.append({"Hệ thống": sysname, "Mức": lvl, "micro-F1": m[key]["micro_F1"],
                                 "P": m[key]["micro_P"], "R": m[key]["micro_R"]})
                rows.append({"Hệ thống": sysname, "Mức": "Môi trường",
                             "micro-F1": m["environmental_detection"]["F1"],
                             "P": m["environmental_detection"]["P"], "R": m["environmental_detection"]["R"]})
            cmp = pd.DataFrame(rows)
            chart = alt.Chart(cmp, title="RAG + LLM so với baseline (F1)").mark_bar(cornerRadiusEnd=4, size=18).encode(
                x=alt.X("Hệ thống:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y("micro-F1:Q", scale=alt.Scale(domain=(0, 1)), title=None),
                color=alt.Color("Hệ thống:N", scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(orient="top")),
                column=alt.Column("Mức:N", title=None),
                tooltip=["Hệ thống", "Mức", alt.Tooltip("micro-F1:Q", format=".3f"), alt.Tooltip("P:Q", format=".3f"),
                         alt.Tooltip("R:Q", format=".3f")]).properties(width=120)
            right.altair_chart(chart)
            right.dataframe(cmp.style.format(precision=3), hide_index=True, width="stretch")

        st.markdown("#### Theo từng disclosure")
        if F_PER_LABEL.exists():
            pl = pd.read_csv(F_PER_LABEL)
            show_bar(st, pl, "gri_code", "f1", "F1 theo disclosure")
            st.dataframe(pl, hide_index=True, width="stretch")
        st.markdown("#### Lỗi nằm ở tầng nào?")
        if F_ERRORS.exists():
            err = pd.read_csv(F_ERRORS)
            st.caption("prefilter_miss: tầng A lọc nhầm · retrieval_miss: nhãn đúng không vào top-k · "
                       "llm_uncertain / llm_miss: LLM không chọn · false_positive: chọn thừa")
            ec = err["error_type"].value_counts().rename_axis("Loại lỗi").reset_index(name="Số lượng")
            show_bar(st, ec, "Loại lỗi", "Số lượng", "Phân bố lỗi",
                     domain=(0, int(ec["Số lượng"].max()) + 1 if not ec.empty else 1))
            st.dataframe(err, hide_index=True, width="stretch")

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
                     hide_index=True, width="stretch", height=600)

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
            st.dataframe(lc, width="stretch")
    if d3:
        st.markdown(f"**Knowledge base (mục 5):** {d3['by_type']} · kiểm tra leakage: "
                    f"{len(d3['leakage_check']['heldout_ids_in_kb'])} mẫu test trong KB, "
                    f"{len(d3['leakage_check']['dropped_near_duplicates'])} thẻ gần trùng bị loại")
    if aug:
        st.markdown(f"**Dữ liệu tăng cường:** {aug['n_records']} mẫu · {aug['by_kind']} · bị loại {aug['dropped']}")

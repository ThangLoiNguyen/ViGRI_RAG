"""VEGA - giao diện gán nhãn GRI 301-308 cho báo cáo thường niên tiếng Việt.

    streamlit run app.py

Tải lên file Excel chưa gán nhãn (sheet "Blocks"). App lọc các block môi trường, gán nhãn GRI cho từng block
bằng Gemma (gemma4:e2b qua Ollama), hiển thị kết quả và cho tải về file Excel đã gán nhãn.
"""
import html
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from vigri.common import F_BASELINE_REPORT, F_CALIBRATION, F_STANDARDS, F_TAXONOMY_AUDIT, F_TRAIN, OUT, load_standards
from vigri.label_excel import (filter_blocks, label_block, prepare_blocks, prepare_knowledge, read_blocks,
                               save_excel)
from vigri.label_excel import ENV_DECISION_THRESHOLD
from vigri.llm import DEFAULT_MODEL, check_ollama

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
LEVEL_LABELS = {
    "DISCLOSURE": "Mã GRI cụ thể",
    "STANDARD": "Nhánh GRI",
    "ENV": "Môi trường chung",
    "NONE": "Không liên quan môi trường",
}
REVIEW_STYLES = {
    "REQUIRED": ("Bắt buộc xác minh", "#fff5f4", "#a52a23", "#edc7c3"),
    "RECOMMENDED": ("Khuyến nghị rà soát", "#fff9ed", "#946200", "#ead8ad"),
    "NOT_FLAGGED": ("Không có cờ hậu kiểm", "#f3f8f4", "#35634d", "#d0e1d5"),
}
LEVEL_COLORS = {"DISCLOSURE": "#155eef", "STANDARD": "#175cd3", "ENV": "#475467", "NONE": "#667085"}

st.set_page_config(page_title="VEGA · Gán nhãn GRI", page_icon="🌿", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
    section[data-testid="stSidebar"], button[data-testid="collapsedControl"] {display:none !important;}
    .block-container {max-width: 1120px; padding-top: 2.6rem; padding-bottom: 4rem;}
    html, body, [class*="css"] {font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;}
    h1, h2, h3 {letter-spacing:-.025em; color:#202b27;}
    h1 {font-size:2.15rem !important; font-weight:650 !important;}
    .vega-brand {font-size:.82rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase;
        color:#38715d; margin:0 0 .8rem;}
    .vega-intro {max-width:720px; color:#66736d; font-size:1.02rem; line-height:1.65; margin-top:-.35rem;}
    .vega-upload-title {font-size:1rem; font-weight:600; color:#34413b; margin:0 0 .25rem;}
    .vega-upload-hint {font-size:.88rem; color:#758079; margin:0 0 .8rem;}
    .vega-status {display:inline-flex; align-items:center; gap:.42rem; margin:.18rem .3rem .18rem 0;
        padding:.28rem .58rem;
        border:1px solid; border-radius:5px; font-size:.82rem; font-weight:600; line-height:1.25;}
    .vega-label {display:inline-flex; align-items:center; margin:.12rem .28rem .12rem 0;
        padding:.24rem .5rem; border:1px solid #d0d5dd; border-radius:4px;
        background:#f9fafb; color:#344054; font-size:.84rem; font-weight:600;}
    .vega-label-primary {background:#eff8ff; border-color:#b2ddff; color:#175cd3;}
    .vega-label-pending {background:#fffaeb; border-color:#fedf89; color:#93370d;}
    .vega-meta {color:#667085; font-size:.88rem; line-height:1.5;}
    .vega-reason {margin:.45rem 0 .85rem; padding:.42rem .68rem; border-left:2px solid #d3b56c;
        background:#fff; color:#5f5134; border-radius:0; font-size:.9rem;}
    .vega-model-reason {margin:.45rem 0 .75rem; padding:.42rem .68rem; border-left:2px solid #b8c5bd;
        background:#fff; color:#47534d; border-radius:0; font-size:.9rem;}
    .vega-evidence {padding:.62rem .78rem; border-left:2px solid #b7c9bd; background:#fafcfb;
        color:#344054; border-radius:0 6px 6px 0; line-height:1.65; white-space:pre-wrap;}
    .vega-source {padding:.8rem .9rem; background:#f8fafc; border:1px solid #eaecf0;
        border-radius:7px; line-height:1.7; white-space:pre-wrap; overflow-wrap:anywhere; color:#344054;}
    div[data-testid="stVerticalBlockBorderWrapper"] {border-color:#e5e9e6; border-radius:8px;}
    div[data-testid="stFileUploader"] section {background:#fafcfb; border:1px dashed #bac9c0; border-radius:7px;}
    div.stButton > button[kind="primary"] {background:#39745e; border-color:#39745e; border-radius:6px;}
    div.stButton > button[kind="primary"]:hover {background:#2e604e; border-color:#2e604e;}
    div.stButton > button[kind="primary"]:disabled {background:#eef2ef; color:#7c8981; border-color:#dce4de;}
    div[data-testid="stExpander"] {border-color:#e5e9e6; border-radius:7px;}
    @media (max-width: 700px) {
        .block-container {padding:1.35rem .9rem 2rem;}
        h1 {font-size:1.75rem !important;}
        .vega-status {font-size:.8rem;}
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang dựng kiến thức từ dữ liệu đã gán nhãn…")
def knowledge(exclude, samples_mtime):
    return prepare_knowledge(exclude)


def review_status_html(tier):
    label, bg, fg, border = REVIEW_STYLES.get(str(tier or "").upper(),
                                               ("Chưa xác định", "#f2f4f7", "#344054", "#d0d5dd"))
    return (f'<span class="vega-status" style="background:{bg};color:{fg};border-color:{border}">'
            f'{html.escape(label)}</span>')


def label_pills(codes, css_class="vega-label-primary"):
    return "".join(f'<span class="vega-label {css_class}">{html.escape(code)}</span>' for code in codes)


# ---------------------------------------------------------------- thông tin và tùy chọn
active_standards = load_standards()
active_codes = [row["gri_code"] for row in active_standards]
zero_shot_codes = []
taxonomy_audit_current = False
if F_TAXONOMY_AUDIT.exists():
    audit = json.loads(F_TAXONOMY_AUDIT.read_text(encoding="utf-8"))
    taxonomy_audit_current = (
        audit.get("protocol", {}).get("canonical_library_sha256") == active_standards[0].get("library_sha256"))
    if taxonomy_audit_current:
        zero_shot_codes = audit.get("lists", {}).get("zero_positive", [])
if taxonomy_audit_current:
    zero_shot_note = (f"{len(zero_shot_codes)} mã zero-shot: {', '.join(zero_shot_codes)}; bắt buộc duyệt"
                      if zero_shot_codes else "không có mã zero-shot theo corpus audit")
else:
    zero_shot_note = "corpus audit không khớp phiên bản thư viện taxonomy runtime"
# ---------------------------------------------------------------- gán nhãn cả file Excel theo block
st.markdown('<div class="vega-brand">VEGA <span aria-hidden="true">·</span> Công cụ gán nhãn</div>',
            unsafe_allow_html=True)
st.title("Gán nhãn báo cáo GRI")
st.markdown('<p class="vega-intro">Tải lên workbook đã trích xuất từ báo cáo thường niên. VEGA tìm các đoạn liên quan đến môi trường và gán mã GRI cho từng block.</p>',
            unsafe_allow_html=True)
with st.container(border=True):
    st.markdown('<p class="vega-upload-title">Chọn workbook Excel</p><p class="vega-upload-hint">Cần có sheet <code>Blocks</code>. Hỗ trợ định dạng .xlsx.</p>',
                unsafe_allow_html=True)
    up = st.file_uploader("Chọn tệp .xlsx", type=["xlsx"], label_visibility="collapsed")
if up is not None:
    st.caption(f"Đã chọn: {up.name}")
    run_label = "Gán nhãn workbook"
else:
    run_label = "Chọn workbook để bắt đầu"

start_clicked = st.button(run_label, type="primary", disabled=up is None)

with st.expander("Tùy chọn xử lý", expanded=False):
    model = st.text_input("Model Ollama", value=DEFAULT_MODEL).strip() or DEFAULT_MODEL
    ollama_err = check_ollama(model)
    if ollama_err:
        st.warning(ollama_err)
    else:
        st.caption(f"Ollama đang chạy · {model}")
    opt1, opt2, opt3 = st.columns([1, 1, 1.3])
    use_llm = opt1.toggle("Dùng LLM (chậm hơn)", value=True,
                          help="LLM đánh giá các mã ứng viên và evidence. Tắt để chỉ dùng baseline TF-IDF + LR.")
    max_blocks = opt2.number_input("Số block tối đa (0 = tất cả)", 0, 5000, 0,
                                   help="Mặc định 0 để không bỏ sót block ở cuối tài liệu.")
    thr = opt3.slider("Ngưỡng lọc môi trường (p_env)", 0.1, 0.9, ENV_DECISION_THRESHOLD, 0.05)
    st.caption(f"Taxonomy runtime: {len(active_codes)} mã · {zero_shot_note}")
    with st.expander("Danh sách mã GRI đang dùng", expanded=False):
        st.caption(" · ".join(active_codes))

if start_clicked:
    if use_llm and ollama_err:
        st.error(ollama_err + " Hoặc tắt \"Dùng LLM\" để chạy bằng baseline.")
        st.stop()
    try:
        blocks = read_blocks(io.BytesIO(up.getvalue()), up.name)
    except Exception as e:
        st.error(f"Không đọc được sheet Blocks trong file này: {e}")
        st.stop()
    try:
        source_mtimes = [p.stat().st_mtime for p in
                         (F_TRAIN, F_CALIBRATION, F_STANDARDS, F_BASELINE_REPORT) if p.exists()]
        know = knowledge(tuple(sorted({b["document_id"] for b in blocks})), max(source_mtimes, default=0))
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except ValueError as e:
        st.error(f"Dữ liệu/taxonomy không hợp lệ: {e}")
        st.stop()
    except MemoryError:
        st.error("Máy hết RAM khi dựng kiến thức. Hãy đóng bớt ứng dụng khác, tắt app (Ctrl+C) "
                 "rồi chạy lại `streamlit run app.py`.")
        st.stop()
    env_blocks = filter_blocks(blocks, know, thr)
    kept = env_blocks[:max_blocks] if max_blocks else env_blocks
    by_block = prepare_blocks(kept, know)
    bar_ = st.progress(0.0, text="Đang gán nhãn…")
    rows = []
    cache = OUT / "llm_raw_blocks" / Path(up.name).stem
    for i, b in enumerate(kept, 1):
        r = label_block(b, by_block.get(b["sample_id"]), know, model, use_llm, cache)
        if r:
            rows.append(r)
        bar_.progress(i / max(len(kept), 1), text=f"{i}/{len(kept)} block")
    bar_.empty()
    label = f"{model} (legacy prompt)" if use_llm else "baseline"
    files = save_excel(io.BytesIO(up.getvalue()), up.name, blocks, pd.DataFrame(rows), label, len(kept))
    st.session_state["file_result"] = {
        "name": up.name, "n_blocks": len(blocks), "n_env": len(env_blocks), "n_kept": len(kept), "rows": rows,
        "who": f"LLM {model} - legacy prompt" if use_llm else "baseline TF-IDF + LR",
        "files": [str(f) for f in files]}

res = st.session_state.get("file_result")
if res:
    df = pd.DataFrame(res["rows"])
    st.subheader("Kết quả gán nhãn")
    st.markdown(f"**{html.escape(res['name'])}** <span class='vega-meta'>· {html.escape(res['who'])}</span>",
                unsafe_allow_html=True)
    st.caption("Màu thể hiện trạng thái hậu kiểm, không phải xác suất đúng. “Không có cờ hậu kiểm” "
               "không đồng nghĩa nhãn đã được chuyên gia xác nhận.")
    d1, d2, _ = st.columns([1, 1, 2])
    for col, f, text in zip((d1, d2), res["files"], ("⬇ File Excel đã gán nhãn", "⬇ Chi tiết từng block")):
        if Path(f).exists():
            col.download_button(text, Path(f).read_bytes(), file_name=Path(f).name, mime=XLSX)
    if df.empty:
        st.info("Không có block nào qua bước lọc môi trường.")
    else:
        if "review_priority" not in df:
            df["review_priority"] = df.apply(
                lambda x: "Cao" if bool(x.get("needs_review")) or float(x.get("confidence", 0)) < 0.60
                else "Trung bình" if float(x.get("confidence", 0)) < 0.80 else "Thấp", axis=1)
        if "review_tier" not in df:
            df["review_tier"] = df.apply(
                lambda x: "REQUIRED" if bool(x.get("needs_review")) else
                "RECOMMENDED" if bool(x.get("review_recommended")) else "NOT_FLAGGED", axis=1)
        if "review_required" not in df:
            df["review_required"] = df["review_tier"] == "REQUIRED"
        metrics_top = st.columns(3)
        metrics_top[0].metric("Block nội dung", res["n_blocks"])
        metrics_top[1].metric("Qua lọc môi trường", res["n_env"])
        metrics_top[2].metric("Có mã GRI", int((df["label_level"] == "DISCLOSURE").sum()))
        metrics_bottom = st.columns(3)
        metrics_bottom[0].metric("Bắt buộc xác minh", int(df["review_required"].sum()))
        metrics_bottom[1].metric("Khuyến nghị rà soát", int((df["review_tier"] == "RECOMMENDED").sum()))
        metrics_bottom[2].metric("Không có cờ hậu kiểm", int((df["review_tier"] == "NOT_FLAGGED").sum()))
        if res["n_kept"] < res["n_env"]:
            st.warning(f"Kết quả chưa đầy đủ: mới gán {res['n_kept']}/{res['n_env']} block qua lọc. "
                       "Các block còn lại để trống nhãn; không dùng lượt chạy này để đánh giá recall.")
        st.markdown("Mức nhãn: " + "".join(
            f'<span class="vega-label" style="border-color:{color};color:{color}">'
            f'{html.escape(LEVEL_LABELS[level])}</span>' for level, color in LEVEL_COLORS.items()),
            unsafe_allow_html=True)
        st.markdown("Hậu kiểm: " + "".join(review_status_html(tier) for tier in REVIEW_STYLES),
                    unsafe_allow_html=True)

        df["_codes"] = df["gri_codes"].map(lambda x: [c for c in str(x).split("; ") if c])
        summ = df.explode("_codes").dropna(subset=["_codes"])
        if not summ.empty:
            st.markdown("**Các mã GRI tìm thấy**")
            tbl = summ.groupby("_codes").agg(n=("block_id", "size"),
                                             trang=("page", lambda x: ", ".join(map(str, sorted(set(x))))),
                                             review=("needs_review", "sum")).reset_index()
            st.dataframe(tbl.rename(columns={"_codes": "Nhãn", "n": "Số block", "trang": "Trang",
                                             "review": "Có cờ hậu kiểm"}), hide_index=True, width="stretch")

        reviews = st.session_state.setdefault("human_reviews", {})
        if reviews:
            review_rows = list(reviews.values())
            st.download_button("Tải quyết định review (CSV)",
                               pd.DataFrame(review_rows).to_csv(index=False).encode("utf-8-sig"),
                               file_name="vega_human_review.csv", mime="text/csv")

        status_labels = {tier: values[0] for tier, values in REVIEW_STYLES.items()}
        f_status = st.selectbox("Trạng thái hậu kiểm", ["Tất cả", *status_labels.values()])
        f1, f2 = st.columns([1, 2])
        level_filter = f1.selectbox("Mức nhãn", ["Tất cả", *LEVEL_LABELS.values()])
        codes = sorted(set(summ["_codes"])) if not summ.empty else []
        pick = f2.multiselect("Lọc theo mã", codes, placeholder="Chọn mã GRI…")
        filtered_rows = []
        for r in df.to_dict("records"):
            tier = str(r.get("review_tier") or "NOT_FLAGGED").upper()
            if f_status and f_status != "Tất cả" and f_status != status_labels.get(tier):
                continue
            if level_filter != "Tất cả" and level_filter != LEVEL_LABELS.get(r.get("label_level"), ""):
                continue
            if pick and not set(pick) & set(r["_codes"]):
                continue
            filtered_rows.append(r)

        if filtered_rows:
            total_pages = max(1, (len(filtered_rows) + 24) // 25)
            p1, p2 = st.columns([1, 3], vertical_alignment="center")
            page = p1.selectbox("Trang kết quả", range(1, total_pages + 1),
                                format_func=lambda n: f"{n} / {total_pages}",
                                key=f"results_page_{res['name']}_{len(filtered_rows)}_{total_pages}")
            p2.caption(f"Hiển thị {(page - 1) * 25 + 1}–{min(page * 25, len(filtered_rows))} "
                       f"trên {len(filtered_rows)} block khớp bộ lọc · 25 block mỗi trang")
            page_rows = filtered_rows[(page - 1) * 25:page * 25]
        else:
            page_rows = []

        for r in page_rows:
            with st.container(border=True):
                tier = str(r.get("review_tier") or "NOT_FLAGGED").upper()
                pending = [c for c in str(r.get("review_codes", "")).split("; ") if c]
                head, status_col = st.columns([4, 1.35], vertical_alignment="center")
                head.markdown(f"#### {html.escape(str(r.get('block_id') or 'Block'))}")
                metadata = [
                    ("Tài liệu", r.get("document_id")), ("Trang", r.get("page")),
                    ("Chương", r.get("chapter")), ("Mục", r.get("section")),
                    ("Tiểu mục", r.get("subsection")), ("Loại", r.get("content_type")),
                ]
                metadata_text = " &nbsp;·&nbsp; ".join(
                    f"{name}: {html.escape(str(value))}" for name, value in metadata
                    if value is not None and not pd.isna(value) and str(value).strip())
                head.markdown(
                    f'<div class="vega-meta">{metadata_text or "Không có metadata bổ sung"}</div>',
                    unsafe_allow_html=True)
                status_col.markdown(review_status_html(tier), unsafe_allow_html=True)

                level = str(r.get("label_level") or "NONE").upper()
                st.markdown(f"**Mức nhãn:** {html.escape(LEVEL_LABELS.get(level, level))}")
                if r["_codes"]:
                    st.markdown("**Nhãn được giữ:** " + label_pills(r["_codes"]), unsafe_allow_html=True)
                elif level == "ENV":
                    st.markdown("**Nhãn được giữ:** " + label_pills(["Môi trường chung"], ""),
                                unsafe_allow_html=True)
                elif level == "STANDARD":
                    st.markdown("**Nhãn được giữ:** " + label_pills(
                        [c for c in str(r.get("gri_standard") or "").split("; ") if c], "vega-label-primary"),
                        unsafe_allow_html=True)
                if pending:
                    st.markdown("**Mã đề xuất chờ xác minh:** " + label_pills(pending, "vega-label-pending"),
                                unsafe_allow_html=True)

                why = str(r.get("review_reason") or "").strip()
                model_reason = str(r.get("reason") or "").strip()
                if why:
                    st.markdown(f'<div class="vega-reason"><b>Lý do hậu kiểm:</b> {html.escape(why)}</div>',
                                unsafe_allow_html=True)
                elif model_reason:
                    st.markdown(f'<div class="vega-model-reason"><b>Lý do gán nhãn:</b> '
                                f'{html.escape(model_reason)}</div>', unsafe_allow_html=True)
                elif tier == "NOT_FLAGGED":
                    st.caption("Không phát hiện cờ hậu kiểm theo các quy tắc hiện tại; kết quả chưa được chuyên gia xác nhận.")

                evidence = str(r.get("evidence") or "").strip()
                st.markdown("**Evidence được trích từ block**")
                if evidence:
                    st.markdown(f'<div class="vega-evidence">{html.escape(evidence)}</div>',
                                unsafe_allow_html=True)
                else:
                    st.caption("Không có evidence được trích cho nhãn hiện tại.")
                with st.expander("Xem nội dung đầy đủ của block"):
                    st.markdown(f'<div class="vega-source">{html.escape(str(r.get("text") or ""))}</div>',
                                unsafe_allow_html=True)

                with st.expander("Chi tiết nhãn"):
                    st.dataframe(pd.DataFrame([r])[["label_level", "gri_codes", "confidence", "source", "review_tier", "review_priority", "reason",
                                                    "review_reason", "candidates"]].rename(columns={
                                     "label_level": "Mức", "gri_codes": "Mã / nhánh",
                                     "confidence": "Điểm vận hành (không phải xác suất)",
                                     "source": "Nguồn dự đoán",
                                     "review_tier": "Trạng thái hậu kiểm",
                                     "review_priority": "Ưu tiên duyệt",
                                     "reason": "Lý do", "review_reason": "Cần duyệt vì",
                                     "candidates": "Candidate"}), hide_index=True, width="stretch")
                    if pending:
                        st.markdown("**Đề xuất theo từng mã (chưa được xác nhận)**")
                    try:
                        assessment_rows = json.loads(r.get("code_assessments") or "[]")
                    except (TypeError, ValueError):
                        assessment_rows = []
                    if assessment_rows:
                        display_rows = []
                        statuses = {"SUPPORTED": "Có bằng chứng", "PARTIAL": "Liên quan một phần",
                                    "INSUFFICIENT": "Chưa đủ bằng chứng", "CONTRADICTED": "Mâu thuẫn"}
                        for item in assessment_rows:
                            status = item.get("validated_status")
                            if status == "SUPPORTED" and not item.get("minimum_gate_passed"):
                                status = "PARTIAL"
                            display_rows.append({
                                "Mã GRI": item.get("code"),
                                "Đánh giá": statuses.get(status, status),
                                "Phân xử hiện tại": item.get("final_disposition"),
                                "Evidence nguyên văn trong block": " | ".join(item.get("target_evidence", [])) or "—",
                                "Định nghĩa theo thư viện": item.get("library_definition", ""),
                                "Yêu cầu báo cáo theo thư viện": "; ".join(
                                    item.get("library_reporting_requirements", [])),
                                "Lưu ý chống gán nhầm": item.get("library_anti_confusion_note", ""),
                                "Không gán khi": "; ".join(item.get("library_exclusion_notes", [])),
                                "Kiểm tra evidence theo cue thư viện": item.get("minimum_gate_reason", ""),
                                "Evidence block lân cận (chỉ tham khảo)": " | ".join(
                                    x.get("quote", "") for x in item.get("context_evidence", [])) or "—",
                            })
                        st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch")

                    review_key = f"{res['name']}::{r['document_id']}::{r['block_id']}"
                    prior = reviews.get(review_key, {})
                    review_codes = list(dict.fromkeys(r["_codes"] + pending))
                    if review_codes:
                        st.markdown("**Quyết định của người duyệt**")
                        prior_accepted = [c for c in str(prior.get("accepted_codes", "")).split("; ") if c]
                        action = st.selectbox("Hành động", ["Chấp nhận", "Từ chối", "Điều chỉnh mã"],
                                              key=f"action_{review_key}")
                        selected_codes = st.multiselect("Mã được chấp nhận sau review", active_codes,
                                                        default=prior_accepted or review_codes,
                                                        key=f"accepted_{review_key}")
                        note = st.text_input("Lý do quyết định (bắt buộc)", value=prior.get("reason", ""),
                                             key=f"review_reason_{review_key}")
                        if st.button("Lưu review", key=f"save_review_{review_key}"):
                            if not note.strip():
                                st.error("Cần ghi lý do trước khi lưu quyết định.")
                            else:
                                if action == "Từ chối":
                                    selected_codes = []
                                reviews[review_key] = {
                                    "source_file": res["name"],
                                    "document_id": r["document_id"], "block_id": r["block_id"],
                                    "page": r["page"], "action": action,
                                    "proposed_codes": "; ".join(review_codes),
                                    "accepted_codes": "; ".join(selected_codes),
                                    "reason": note.strip(),
                                }
                                st.session_state["human_reviews"] = reviews
                                st.success("Review đã lưu trong phiên hiện tại. Tải CSV để lưu trữ lâu dài.")
                                st.rerun()
                        if prior:
                            st.caption(f"Đã review: {prior['action']} · mã chấp nhận: "
                                       f"{prior['accepted_codes'] or 'không có'} · {prior['reason']}")
        if not filtered_rows:
            st.info("Không có block nào khớp bộ lọc.")

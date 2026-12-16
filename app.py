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
LEVEL_STYLE = {  # nền sáng + chữ đen để đọc được ở cả giao diện sáng và tối
    "DISCLOSURE": ("#c6f6d5", "Mã GRI cụ thể"),
    "STANDARD": ("#bee3f8", "Chỉ nhánh GRI"),
    "ENV": ("#e2e8f0", "Môi trường chung"),
}

st.set_page_config(page_title="VEGA", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Đang dựng kiến thức từ dữ liệu đã gán nhãn…")
def knowledge(exclude, samples_mtime):
    return prepare_knowledge(exclude)


def block_html(r):
    text = html.escape(r["text"])
    style = LEVEL_STYLE.get(r["label_level"])
    if not style:
        return f"<div style='line-height:1.9;opacity:0.75'>{text}</div>"
    warn = (" ⚠" if r.get("review_tier") == "REQUIRED" else
            " ◷" if r.get("review_tier") == "RECOMMENDED" else "")
    return (f"<div style='line-height:1.9'><span style='background:{style[0]};color:#1a202c;padding:1px 3px;"
            f"border-radius:4px'>{text} <b style='font-size:0.8em'>[{r['gri_codes'] or 'ENV'}{warn}]</b></span></div>")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🌿 VEGA")
st.sidebar.caption("Gán nhãn công bố môi trường GRI 301–308 trong báo cáo thường niên tiếng Việt")
active_standards = load_standards()
active_codes = [row["gri_code"] for row in active_standards]
zero_shot_codes = []
if F_TAXONOMY_AUDIT.exists():
    audit = json.loads(F_TAXONOMY_AUDIT.read_text(encoding="utf-8"))
    if audit.get("protocol", {}).get("canonical_library_sha256") == active_standards[0].get("library_sha256"):
        zero_shot_codes = audit.get("lists", {}).get("zero_positive", [])
zero_shot_note = (f"{len(zero_shot_codes)} mã zero-shot: {', '.join(zero_shot_codes)}; bắt buộc duyệt"
                  if zero_shot_codes else "số mã zero-shot chưa đồng bộ với corpus audit")
st.sidebar.caption(f"Taxonomy runtime: {len(active_codes)} mã · {zero_shot_note}")
model = st.sidebar.text_input("Model Ollama", value=DEFAULT_MODEL).strip() or DEFAULT_MODEL
ollama_err = check_ollama(model)
if ollama_err:
    st.sidebar.warning(ollama_err)
else:
    st.sidebar.success(f"Ollama đang chạy · {model}")

# ---------------------------------------------------------------- gán nhãn cả file Excel theo block
st.title("Gán nhãn GRI cho file Excel")
st.markdown("Tải lên **file Excel chưa gán nhãn** (đầu ra bước PDF → Excel, có sheet `Blocks`). Model lọc các "
            "block môi trường rồi gán nhãn **cho cả block**: một hoặc nhiều mã GRI cụ thể, chỉ nhánh GRI, "
            "môi trường chung hoặc không liên quan.")
up = st.file_uploader("File Excel", type=["xlsx"], label_visibility="collapsed")
o1, o2, o3 = st.columns(3)
use_llm = o1.toggle("Dùng LLM (chính xác hơn, chậm hơn)", value=True,
                    help="Tắt: chỉ dùng baseline TF-IDF + LR, không cần Ollama, vài giây là xong.")
prompt_variant = st.sidebar.selectbox(
    "Prompt ph?n lo?i disclosure", ["legacy", "enriched"], index=0,
    help="Enriched b? sung taxonomy/topic v? ph?n bi?t m? anh em. Validation 52 block ch?a cho th?y micro-F1 ho?c exact match cu?i t?ng; ENV recall gi?m nh?, n?n legacy v?n l? m?c ??nh.")
max_blocks = o2.number_input("Số block môi trường tối đa (0 = tất cả)", 0, 5000, 0,
                             help="Mặc định 0 để không bỏ sót block ở cuối tài liệu. Chỉ đặt giới hạn khi chạy thử.")
thr = o3.slider("Ngưỡng lọc block môi trường (p_env)", 0.1, 0.9, ENV_DECISION_THRESHOLD, 0.05)

if up is not None and st.button("▶ Gán nhãn file", type="primary"):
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
        r = label_block(b, by_block.get(b["sample_id"]), know, model, use_llm, cache,
                        prompt_variant=prompt_variant)
        if r:
            rows.append(r)
        bar_.progress(i / max(len(kept), 1), text=f"{i}/{len(kept)} block")
    bar_.empty()
    label = f"{model} ({prompt_variant})" if use_llm else "baseline"
    files = save_excel(io.BytesIO(up.getvalue()), up.name, blocks, pd.DataFrame(rows), label, len(kept))
    st.session_state["file_result"] = {
        "name": up.name, "n_blocks": len(blocks), "n_env": len(env_blocks), "n_kept": len(kept), "rows": rows,
        "who": f"LLM {model} - prompt {prompt_variant}" if use_llm else "baseline TF-IDF + LR",
        "files": [str(f) for f in files]}

res = st.session_state.get("file_result")
if res:
    df = pd.DataFrame(res["rows"])
    st.subheader(f"Kết quả: {res['name']}")
    st.caption(f"Gán bởi {res['who']}. Điểm vận hành chỉ xếp hạng rủi ro, không phải xác suất đúng. "
               "⚠ là bắt buộc review; ◷ là khuyến nghị review; không có biểu tượng không đồng nghĩa đã được xác nhận đúng.")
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
        m = st.columns(6)
        m[0].metric("Block nội dung", res["n_blocks"])
        m[1].metric("Block qua lọc môi trường", res["n_env"])
        m[2].metric("Block liên quan môi trường", int((df["label_level"] != "NONE").sum()))
        m[3].metric("Block có mã GRI", int((df["label_level"] == "DISCLOSURE").sum()))
        m[4].metric("Bắt buộc review ⚠", int(df["review_required"].sum()))
        m[5].metric("Khuyến nghị review ◷", int((df["review_tier"] == "RECOMMENDED").sum()))
        if res["n_kept"] < res["n_env"]:
            st.warning(f"Kết quả chưa đầy đủ: mới gán {res['n_kept']}/{res['n_env']} block qua lọc. "
                       "Các block còn lại để trống nhãn; không dùng lượt chạy này để đánh giá recall.")
        st.markdown(" ".join(f"<span style='background:{c};color:#1a202c;padding:2px 8px;border-radius:4px'>"
                             f"{name}</span>" for c, name in LEVEL_STYLE.values())
                    + " <span style='opacity:0.75'>không liên quan</span>", unsafe_allow_html=True)

        df["_codes"] = df["gri_codes"].map(lambda x: [c for c in str(x).split("; ") if c])
        summ = df.explode("_codes").dropna(subset=["_codes"])
        if not summ.empty:
            st.markdown("**Các mã GRI tìm thấy**")
            tbl = summ.groupby("_codes").agg(n=("block_id", "size"),
                                             trang=("page", lambda x: ", ".join(map(str, sorted(set(x))))),
                                             review=("needs_review", "sum")).reset_index()
            st.dataframe(tbl.rename(columns={"_codes": "Nhãn", "n": "Số block", "trang": "Trang",
                                             "review": "Cần duyệt ⚠"}), hide_index=True, width="stretch")

        f1, f2 = st.columns([1, 2])
        view = f1.radio("Hiển thị", ["Mọi block môi trường", "Block có mã GRI", "Bắt buộc review", "Khuyến nghị review"])
        codes = sorted(set(summ["_codes"])) if not summ.empty else []
        pick = f2.multiselect("Lọc theo mã", codes, placeholder="Chọn mã GRI…")
        shown = 0
        for r in df.to_dict("records"):
            if view == "Mọi block môi trường" and r["label_level"] == "NONE":
                continue
            if view == "Block có mã GRI" and not r["_codes"]:
                continue
            if view == "Bắt buộc review" and r.get("review_tier") != "REQUIRED":
                continue
            if view == "Khuyến nghị review" and r.get("review_tier") != "RECOMMENDED":
                continue
            if pick and not set(pick) & set(r["_codes"]):
                continue
            with st.container(border=True):
                st.markdown(f"**{r['block_id']}** · trang {r['page']} · {r['section'] or '—'}"
                            + (f" · **{', '.join(r['_codes'])}**" if r["_codes"] else ""))
                st.markdown(block_html(r), unsafe_allow_html=True)
                with st.expander("Chi tiết nhãn"):
                    st.dataframe(pd.DataFrame([r])[["label_level", "gri_codes", "confidence", "review_tier", "review_priority", "reason",
                                                    "review_reason", "candidates"]].rename(columns={
                                     "label_level": "Mức", "gri_codes": "Mã / nhánh",
                                     "confidence": "Điểm vận hành (không phải xác suất)",
                                     "review_tier": "Trạng thái review",
                                     "review_priority": "Ưu tiên duyệt",
                                     "reason": "Lý do", "review_reason": "Cần duyệt vì",
                                     "candidates": "Candidate"}), hide_index=True, width="stretch")
            shown += 1
        if not shown:
            st.info("Không có block nào khớp bộ lọc.")

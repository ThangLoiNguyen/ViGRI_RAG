"""Gán nhãn GRI 301-308 cho MỘT file Excel chưa gán nhãn (sheet "Blocks", đầu ra bước PDF -> Excel), theo BLOCK.

Luồng:
  1. Lọc môi trường: block có p_env (baseline TF-IDF + LR) >= ngưỡng hoặc có từ khóa môi trường.
     Block không qua lọc -> FALSE, không gọi LLM (tiết kiệm thời gian).
  2. Mỗi block môi trường được gán nguyên đoạn (không chia câu), giống cách nhóm gán nhãn, ở 1 trong 4 mức:
        DISCLOSURE  "GRI 30x-y"  đoạn công bố cụ thể nội dung của mã (có thể nhiều mã)
        STANDARD    "GRI 30x"    đoạn thuộc rõ nhánh nhưng không đủ cụ thể cho mã nào
        ENV         (không mã)   môi trường chung: cam kết, định hướng, khẳng định tuân thủ...
        NONE        (không mã)   đoạn không liên quan môi trường
     Candidate = retriever (thẻ GRI) + baseline (học từ nhãn của nhóm). Mỗi block MỘT lần gọi LLM (Gemma qua Ollama).
  3. Hậu kiểm + đánh dấu cần người duyệt: UNCERTAIN, độ tin cậy thấp, mã ngoài candidate,
     LLM và baseline lệch nhau mạnh, văn bản OCR lỗi/mất dấu, LLM không trả kết quả.

Kiến thức (KB + baseline) được dựng từ toàn bộ block đã gán nhãn (data/processed/samples.jsonl.gz),
bỏ các block cùng document_id với file đầu vào.

Kết quả hiển thị trong app (streamlit run app.py) hoặc in ra màn hình, và được lưu (không sửa file gốc):
  outputs/labeled/<tên>.gri_labeled.xlsx    bản sao file gốc, giữ nguyên sheet và thứ tự; sheet Blocks có
                                            6 cột nhãn, đúng định dạng nhóm gán
  outputs/labeled/<tên>.gri_details.xlsx    chi tiết từng block đã gán (mức, độ tin cậy, lý do; sheet Labels)
                                            + tổng hợp (sheet Summary)

Dùng:
  python -m vigri.label_excel examples\\HPG_2023_BCTN.xlsx                    # Gemma gemma4:e2b qua Ollama
  python -m vigri.label_excel examples\\HPG_2023_BCTN.xlsx --max-blocks 20    # chạy thử 20 block môi trường đầu
  python -m vigri.label_excel examples\\HPG_2023_BCTN.xlsx --no-llm           # chỉ baseline, không cần Ollama
"""
import argparse
import hashlib
import json
import pickle
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill

from vigri.common import (F_BASELINE_REPORT, F_CALIBRATION, F_CONTRASTS, F_RARE_LABEL_QUEUE, F_SAMPLES, F_STANDARDS, F_TRAIN, OUT, ROOT, clean_reason,
                          is_substring, norm_text, parse_disclosures, read_jsonl, reason_says_general, to_standard,
                          assert_no_external_holdout_records)
from vigri.d2_dataset import blocks_to_records
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, fit_calibration, predict_baseline
from vigri.d4_retrieve import (DEFAULT_GLOBAL_HEDGE, DEFAULT_MAX_STANDARDS,
                               DEFAULT_RELATIVE_THRESHOLD, DEFAULT_SCORE_FLOOR,
                               retrieve, retrieve_hierarchical)
from vigri.d5_classify import fuse_candidates, kb_from_cards, limit_candidates_by_standard, nearest
from vigri.llm import DEFAULT_MODEL, cached_call, check_ollama, extract_json
from vigri.rules import (business_only_non_environmental, library_evidence_gate,
                         has_environmental_measurement, is_commitment, mentions_material_quantity,
                         topic_mismatch, topic_supported, social_work_environment_only)

LABEL_COLS = ["is_environmental", "gri_standard", "gri_disclosure", "evidence", "needs_review", "note"]
LEVELS = {"DISCLOSURE", "STANDARD", "ENV", "NONE"}
MAX_BLOCK_CANDIDATES = 7
BASELINE_CANDIDATE_MIN_SCORE = 0.05  # chọn trên validation: tăng recall@7, test không tham gia
LOW_CONFIDENCE = 0.6
MAX_UNCALIBRATED_CONFIDENCE = 0.89


def _saved_threshold(name, default):
    """Đọc threshold đã khóa từ benchmark; fallback an toàn khi artifact chưa tồn tại."""
    try:
        report = json.loads(F_BASELINE_REPORT.read_text(encoding="utf-8"))
        return float(report.get("thresholds", {}).get(name, default))
    except (OSError, ValueError, TypeError):
        return float(default)


def _saved_baseline_options():
    """Load model settings from the benchmark matching the active corpus release."""
    defaults = {"hierarchical": False, "include_env_hard_negatives": False,
                "estimator": "logreg", "logreg_c": 4.0, "feature_mode": "word_char"}
    try:
        report = json.loads(F_BASELINE_REPORT.read_text(encoding="utf-8"))
        saved = report.get("protocol", {}).get("baseline_options", {})
        if saved.get("estimator") in {"logreg", "sgd"}:
            defaults["estimator"] = saved["estimator"]
        if saved.get("feature_mode") in {"word", "char", "word_char"}:
            defaults["feature_mode"] = saved["feature_mode"]
        if isinstance(saved.get("hierarchical"), bool):
            defaults["hierarchical"] = saved["hierarchical"]
        if isinstance(saved.get("include_env_hard_negatives"), bool):
            defaults["include_env_hard_negatives"] = saved["include_env_hard_negatives"]
        value = float(saved.get("logreg_c", defaults["logreg_c"]))
        if 0.01 <= value <= 100.0:
            defaults["logreg_c"] = value
    except (OSError, ValueError, TypeError):
        pass
    return defaults


ENV_DECISION_THRESHOLD = _saved_threshold("environmental", 0.5)
DISCLOSURE_THRESHOLD = _saved_threshold("disclosure_global", 0.70)


def _saved_retrieval_policy():
    defaults = {"score_floor": DEFAULT_SCORE_FLOOR,
                "relative_threshold": DEFAULT_RELATIVE_THRESHOLD,
                "max_standards": DEFAULT_MAX_STANDARDS,
                "global_hedge": DEFAULT_GLOBAL_HEDGE,
                "retrieval_type": "hierarchical_standard_threshold_with_global_hedge",
                "retriever_k": 5, "max_candidates": MAX_BLOCK_CANDIDATES}
    for report_path in (F_BASELINE_REPORT,):
        try:
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            protocol = saved.get("protocol", {})
            policy = protocol.get("candidate_policy", {})
            if (policy.get("retrieval_thresholds_selected_on") == "validation"
                    and policy.get("candidate_caps_tested") == [7, 8]):
                for key in defaults:
                    if key in policy:
                        defaults[key] = type(defaults[key])(policy[key])
                break
        except (OSError, ValueError, TypeError):
            continue
    return defaults


RETRIEVAL_POLICY = _saved_retrieval_policy()
ADDITIONAL_DISCLOSURE_THRESHOLD = 0.85  # ngưỡng cao: chỉ phục hồi mã có baseline rất mạnh
MAX_RECOVERED_DISCLOSURES = 2           # tránh biến hậu kiểm thành bộ gán nhãn thứ hai thiếu kiểm soát
STANDARD_THRESHOLD = 0.35
MAX_BLOCK_CHARS = 3000     # cắt block quá dài trong prompt (model nhỏ như gemma4:e2b)
VI_CHARS = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
ENV_KEYWORDS = ["môi trường", "biến đổi khí hậu", "thiên tai", "phát thải", "khí nhà kính", "co2", "carbon", "net zero", "năng lượng", "điện năng",
                "tiết kiệm điện", "tiết kiệm năng lượng",
                "kwh", "điện mặt trời", "nhiên liệu", "nước thải", "nguồn nước", "sử dụng nước", "chất thải",
                "rác thải", "tái chế", "nguyên vật liệu", "bao bì", "đa dạng sinh học", "trồng cây", "trồng rừng",
                "khí thải", "iso 14001", "xanh", "bền vững"]

# Các block này thường là nhãn điều hướng/heading bị OCR gắn nhầm thành list_item hoặc text.
# Chúng cung cấp context cho block sau, nhưng không đủ bằng chứng để nhận disclosure.
GENERIC_HEADING_RE = re.compile(
    r"^(?:các?\s+)?(?:vấn đề|nội dung|khía cạnh|chủ đề|hoạt động)\s+(?:về|liên quan đến)\s+"
    r"(?P<topic>môi trường|xã hội|quản trị|esg)$|"
    r"^(?P<generic>hệ thống quản trị(?: tích hợp)?|phát triển bền vững|môi trường|xã hội|quản trị)$",
    re.I,
)
# Theo guideline/dữ liệu silver hiện tại, heading "Phát triển bền vững" được giữ ở mức
# ENV (không disclosure). Các heading xã hội/quản trị vẫn là NONE.
ENV_HEADING_TOPICS = {"môi trường", "phát triển bền vững"}
TABLE_CAPTION_RE = re.compile(r"^(?:bảng|hình|sơ đồ)\s*\d+\s*[-:.)]", re.I)

def text_quality(text):
    """Cờ chất lượng OCR: mất dấu tiếng Việt hoặc nhiều ký tự lạ (vd file DBC 2023/2024)."""
    t = unicodedata.normalize("NFC", text or "").lower()
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 40:
        return None
    vi_ratio = sum(c in VI_CHARS for c in letters) / len(letters)
    odd = sum(1 for c in t if c == "�" or unicodedata.category(c) in ("Co", "Cn"))
    if odd:
        return "văn bản có ký tự lỗi (OCR)"
    if vi_ratio < 0.05:
        return "văn bản nghi mất dấu tiếng Việt"
    return None


def deterministic_short_block_level(block):
    """Trả ``(level, reason)`` cho mảnh OCR/semantic heading chắc chắn, ngược lại ``(None, None)``.

    Không áp luật này cho table đã linearize vì một ô số ngắn vẫn có thể mang nghĩa khi
    đi cùng header trong cùng target. Chỉ loại numeric fragment đứng độc lập và một tập
    heading chung có mẫu rõ ràng; không dùng ngưỡng số từ rộng để tránh mất recall.
    """
    text = str(block.get("target_text") or "").strip()
    if not text or block.get("content_type") == "table":
        return None, None
    compact = re.sub(r"\s+", " ", text)
    block_type = str(block.get("block_type") or "").casefold()
    is_table_caption = block_type in {"caption", "table_caption", "figure_caption"} or bool(
        TABLE_CAPTION_RE.match(compact))
    if is_table_caption:
        level = "ENV" if target_environmental_signal(compact) else "NONE"
        return level, "caption/tiêu đề bảng chỉ làm ngữ cảnh, không đủ bằng chứng để gán disclosure"
    if len(compact) <= 40 and not any(c.isalpha() for c in compact):
        return "NONE", "mảnh OCR chỉ có số/ký hiệu, không đủ nội dung để gán nhãn"
    match = GENERIC_HEADING_RE.fullmatch(norm_text(compact))
    if not match:
        return None, None
    topic = match.group("topic") or match.group("generic") or ""
    if topic in ENV_HEADING_TOPICS:
        return "ENV", "semantic heading về môi trường; chỉ dùng làm context, không gán disclosure"
    return "NONE", "semantic heading chung/ngoài môi trường; không phải block công bố"


# ---------------------------------------------------------------- prompt mức block
BLOCK_SCHEMA = """{
  "block_id": "<block_id>",
  "level": "DISCLOSURE" | "STANDARD" | "ENV" | "NONE",
  "selected_standards": ["GRI 301", "GRI 302", ...],
  "gri_codes": ["GRI 30x-y", "GRI 30x", ...]  (DISCLOSURE/STANDARD: một hoặc nhiều mã; ENV, NONE: []),
  "evidence": {"GRI 30x-y": ["<trích dẫn nguyên văn từ target>"], "ENV": ["<trích dẫn>"]},
  "candidate_assessments": {"GRI 30x-y": {"code": "GRI 30x-y", "status": "SUPPORTED" | "PARTIAL" | "INSUFFICIENT" | "CONTRADICTED",
    "evidence": ["<verbatim target quote>"],
    "context_evidence": [{"source_block_id": "<adjacent block ID>", "quote": "<verbatim context quote>"}]}, ...},
  "decision": "YES" | "UNCERTAIN", "confidence": <0..1>, "reason": "<lý do ngắn bằng TIẾNG VIỆT>"
}"""


def block_output_schema(block_id, candidates, context_block_ids=()):
    """JSON Schema thật dùng cho constrained decoding của Ollama.

    Schema được tạo theo candidate của từng block. Hậu kiểm deterministic vẫn là
    lớp bảo vệ cuối vì schema chỉ đảm bảo cấu trúc, không đảm bảo nội dung đúng.
    """
    candidates = list(dict.fromkeys(candidates))
    context_block_ids = list(dict.fromkeys(str(x) for x in context_block_ids if x))
    standards = [f"GRI 30{i}" for i in range(1, 9)]
    allowed_codes = candidates + standards
    context_evidence = {
        "type": "object",
        "properties": {
            "source_block_id": {"type": "string", "enum": context_block_ids or ["NO_CONTEXT"]},
            "quote": {"type": "string", "maxLength": 320},
        },
        "required": ["source_block_id", "quote"],
        "additionalProperties": False,
    }
    assessment_properties = {}
    for code in candidates:
        assessment_properties[code] = {
            "type": "object",
            "properties": {
                "code": {"type": "string", "const": code},
                "status": {"type": "string", "enum": ["SUPPORTED", "PARTIAL", "INSUFFICIENT", "CONTRADICTED"]},
                "evidence": {"type": "array", "maxItems": 1,
                             "items": {"type": "string", "maxLength": 320}},
                "context_evidence": {"type": "array", "maxItems": 2, "items": context_evidence},
            },
            "required": ["code", "status", "evidence", "context_evidence"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {
            "block_id": {"type": "string", "const": str(block_id)},
            "level": {"type": "string", "enum": ["DISCLOSURE", "STANDARD", "ENV", "NONE"]},
            "selected_standards": {"type": "array", "uniqueItems": True,
                                   "items": {"type": "string", "enum": standards}},
            "gri_codes": {"type": "array", "items": {"type": "string", "enum": allowed_codes}},
            "evidence": {
                "type": "object",
                "propertyNames": {"enum": allowed_codes + ["ENV"]},
                "additionalProperties": {"type": "array", "maxItems": 2,
                                         "items": {"type": "string", "maxLength": 500}},
            },
            "candidate_assessments": {
                "type": "object", "properties": assessment_properties,
                "required": candidates, "additionalProperties": False,
            },
            "decision": {"type": "string", "enum": ["YES", "UNCERTAIN"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string", "maxLength": 240},
        },
        "required": ["block_id", "level", "selected_standards", "gri_codes", "evidence", "candidate_assessments",
                     "decision", "confidence", "reason"],
        "additionalProperties": False,
    }

BLOCK_RULES = """NGÔN NGỮ: trường "reason" viết bằng TIẾNG VIỆT, ngắn gọn.

NGUỒN CHUẨN: Chỉ áp dụng định nghĩa, yêu cầu báo cáo, cue đưa vào, ghi chú loại trừ và lưu ý chống gán nhầm
được cung cấp trong từng thẻ GRI từ thư viện runtime. Không tự bổ sung ngưỡng, số liệu bắt buộc, ví dụ hoặc
quy tắc chuyên biệt cho một mã nếu nội dung đó không có trong thẻ thư viện. Đặc biệt, không mặc định mọi disclosure
đều cần số liệu định lượng; làm theo yêu cầu báo cáo của chính mã đó.

Gán nhãn cho toàn bộ target. Nội dung chỉ nói về chi phí/giá/thị trường mà không có evidence môi trường theo thư viện
-> NONE. Nội dung môi trường chung nhưng chưa đáp ứng định nghĩa/yêu cầu cụ thể nào -> ENV. Chỉ chọn mã con khi
target đáp ứng định nghĩa và yêu cầu báo cáo ghi trong thẻ tương ứng; nếu chỉ có một phần căn cứ, dùng PARTIAL.
Chọn nhiều mã khi target có evidence độc lập cho từng mã. Candidate/retriever score không phải evidence. candidate_assessments MUST be an object keyed by every candidate code; include each key exactly once.

Đánh giá độc lập từng mã disclosure trong "candidate_assessments": SUPPORTED khi evidence trong target đáp ứng
yêu cầu theo thẻ; PARTIAL khi liên quan nhưng thiếu một phần yêu cầu; INSUFFICIENT khi không có căn cứ phù hợp;
CONTRADICTED khi target thể hiện thông tin ngược với yêu cầu được nêu trong thẻ. Trả đúng một assessment mỗi mã.
Evidence phải là trích dẫn nguyên văn liên tục từ target. Không dùng context, ví dụ, candidate hoặc score làm evidence.
Evidence ở block lân cận chỉ ghi riêng trong context_evidence và không thay thế căn cứ của target.

"selected_standards" giải thích phân cấp, không thay thế "gri_codes". DISCLOSURE = có mã GRI 30x-y;
STANDARD = có nhánh GRI 30x nhưng không đáp ứng disclosure cụ thể; ENV = chủ đề môi trường chung;
NONE = không liên quan môi trường. ENV/NONE không có mã GRI. Khi không chắc, chọn UNCERTAIN và confidence thấp."""


def build_block_prompt(block, candidates, kb, prev_text="", next_text=""):
    section = " > ".join(x for x in [block.get("chapter"), block.get("section_title"), block.get("subsection_title")] if x)
    lines = ["TASK:", "Gán nhãn GRI môi trường (GRI 301-308) cho CẢ ĐOẠN VĂN trích từ báo cáo thường niên.",
             "", BLOCK_RULES, "",
             "NGỮ CẢNH:", f"Document: {block['document_id']} | Page: {block['page']} | Section: {section or '-'}",
             f"Đoạn trước (chỉ context, không làm evidence): {(prev_text or '(không có)')[:250]}",
             f"Đoạn sau (chỉ context, không làm evidence): {(next_text or '(không có)')[:250]}", "",
             "ĐOẠN VĂN CẦN GÁN NHÃN:", block["target_text"][:MAX_BLOCK_CHARS], ""]
    prev_id, next_id = block.get("_prev_block_id"), block.get("_next_block_id")
    lines[7] = f"Đoạn trước [source_block_id={prev_id or 'không có'}, page={block.get('_prev_page') or '-'}] " \
               f"(context, không dùng làm evidence target): {(prev_text or '(không có)')[:250]}"
    lines[8] = f"Đoạn sau [source_block_id={next_id or 'không có'}, page={block.get('_next_page') or '-'}] " \
               f"(context, không dùng làm evidence target): {(next_text or '(không có)')[:250]}"
    lines.insert(9, "Evidence trong target chỉ dùng để quyết định nhãn chính. Nếu block liền kề giúp hiểu con số/đại từ, "
                    "ghi riêng context_evidence kèm source_block_id; không dùng thay evidence target và không tự kết luận disclosure.")
    general = nearest(block["target_text"], kb["general"], 2)
    if general:
        lines.append("VÍ DỤ MỨC ENV (môi trường chung, KHÔNG gán mã):")
        lines += [f"- {g['text'][:250]}" for g in general]
        lines.append("")
    grouped = defaultdict(list)
    for code in candidates:
        grouped[to_standard(code)].append(code)
    lines.append("CÂY CANDIDATE (ENV → GRI standard → mã disclosure):")
    for standard in sorted(grouped):
        lines.append(f"- ENV → {standard}")
        for code in grouped[standard]:
            lines.append(f"  - {standard} → {code}")
    lines.append("")
    for i, c in enumerate(candidates, 1):
        card = kb["cards"][c]
        lines += [f"CANDIDATE {i}: {card['gri_code']} - {card['title_vi']}",
                  f"  Tên GRI: {card.get('title_en', '')} · Phiên bản: {card.get('version', '')}",
                  f"  Định nghĩa: {card['description']}",
                  f"  Yêu cầu báo cáo theo thư viện: {'; '.join(card.get('reporting_requirements', [])) or '-'}",
                  *([f"  Ranh giới chống gán nhầm theo thư viện: {card['library_anti_confusion_note']}"]
                    if card.get("library_anti_confusion_note") else []),
                  *([f"  Tình trạng theo thư viện: {card['library_status']}"]
                    if card.get("library_status") else []),
                  *(["  Lưu ý: mô tả thư viện là bản tóm tắt để phân loại block, không thay thế toàn văn/yêu cầu báo cáo GRI."]
                    if card.get("guidance_scope") == "library_summary_not_full_standard" else []),
                  f"  Nên gán khi: {', '.join(card['inclusion_cues'])}",
                  f"  Không gán khi: {'; '.join(card['exclusion_notes']) or '-'}"]
        for ex in nearest(block["target_text"], kb["examples"].get(c, []), 1):
            lines.append(f"  Ví dụ tham khảo về cách diễn đạt (thẻ thư viện luôn ưu tiên): {ex['text'][:180]}")
            if ex.get("evidence"):
                lines.append(f"  Evidence ví dụ: {' | '.join(ex['evidence'])[:160]}")
    lines += ["", "NHẮC LẠI: chỉ nội dung dưới mục ĐOẠN VĂN CẦN GÁN NHÃN được dùng làm bằng chứng; "
                   "không sao chép nội dung ví dụ hoặc candidate. Ví dụ không tạo thêm quy tắc và không được lấn át thẻ GRI.",
              f"MÃ DISCLOSURE ĐƯỢC PHÉP: {', '.join(candidates) or '-'}. "
                  f"Nhánh (chỉ GRI 30x) được dùng GRI 301 đến GRI 308.",
              "", "OUTPUT:", "Trả về DUY NHẤT JSON đúng schema:",
              BLOCK_SCHEMA.replace("<block_id>", block["sample_id"])]
    return "\n".join(lines)


def block_candidates(cand_lists):
    """Gộp candidate, giữ ít nhất một mã tốt nhất cho mỗi standard trước khi lấp đầy cap."""
    return limit_candidates_by_standard(cand_lists, RETRIEVAL_POLICY["max_candidates"])


def validate_block(item, allowed, valid_standards, valid_codes=None):
    """Chuẩn hóa nhãn một block; trả về (level, codes, decision, confidence, reason, issues).
    codes: mã "GRI 30x-y" và nhánh "GRI 30x" (nhánh đã có mã con thì bỏ)."""
    issues = []
    level = str(item.get("level") or "").upper()
    raw = item.get("gri_codes", item.get("gri_code")) or []
    raw = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    discl, stds = [], []
    for c in (x for x in raw if isinstance(x, str)):
        found = parse_disclosures(c)
        std = re.findall(r"GRI\s*(30[1-8])", c)
        if found:
            code = found[0]
            if valid_codes is not None and code not in valid_codes:
                issues.append(f"mã {code} ngoài taxonomy runtime ViGRI")
            elif code in allowed:
                discl.append(code)
            else:
                issues.append(f"mã {code} ngoài candidate")
                stds.append(to_standard(code))           # mã active nhưng ngoài candidate: hạ về mức nhánh
        elif std:
            if f"GRI {std[0]}" in valid_standards:
                stds.append(f"GRI {std[0]}")
            else:
                issues.append("nhánh GRI không hợp lệ")
    discl = list(dict.fromkeys(discl))
    codes = discl + [s for s in dict.fromkeys(stds) if s not in {to_standard(d) for d in discl}]
    if level not in LEVELS:
        issues.append("mức nhãn không hợp lệ")
        level = "DISCLOSURE" if discl else "STANDARD" if codes else "ENV"
    if level in ("ENV", "NONE"):
        codes = []
    elif not codes:
        issues.append(f"{level} nhưng không có mã hợp lệ")
        level = "ENV"
    else:
        level = "DISCLOSURE" if discl else "STANDARD"
    decision = str(item.get("decision") or "YES").upper()
    try:
        conf = float(item.get("confidence", 0.7))
    except (TypeError, ValueError):
        conf = 0.5
    reason, hidden = clean_reason(item.get("reason"))
    if hidden:
        issues.append("lý do không phải tiếng Việt")
    if codes and reason_says_general(reason):
        issues.append("lý do nói đoạn là chung chung/cam kết nhưng nhãn lại là mã hoặc nhánh GRI")
    return level, codes, decision, conf, reason, issues


def validated_candidate_assessments(item, allowed, text, kb, context_texts=None):
    """Chuẩn hóa assessment one-vs-rest; bỏ code/evidence ngoài target thay vì tin LLM."""
    allowed = set(allowed or ())
    out = {
        code: {"status": "INSUFFICIENT", "model_status": "MISSING",
               "supported": False, "evidence": [], "context_evidence": [],
               "assessment_issue": "missing candidate assessment"}
        for code in allowed
    }
    raw = item.get("candidate_assessments") if isinstance(item, dict) else None
    if isinstance(raw, dict):
        rows = []
        for key, value in raw.items():
            if isinstance(value, dict):
                rows.append({**value, "code": value.get("code", key)})
    elif isinstance(raw, list):
        # Read legacy array responses, but current schema emits a keyed object so
        # each candidate is required exactly once by constrained decoding.
        rows = raw
    else:
        return out
    seen = set()
    duplicates = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        found = parse_disclosures(str(row.get("code") or ""))
        if not found or found[0] not in allowed:
            continue
        code = found[0]
        if code in seen:
            duplicates.add(code)
            continue
        seen.add(code)
        status = str(row.get("status") or "INSUFFICIENT").upper()
        if status not in {"SUPPORTED", "PARTIAL", "INSUFFICIENT", "CONTRADICTED"}:
            status = "INSUFFICIENT"
        model_status = status
        spans = row.get("evidence") or []
        spans = [spans] if isinstance(spans, str) else spans if isinstance(spans, list) else []
        valid = [str(span).strip() for span in spans
                 if isinstance(span, str) and is_substring(span, text)
                 and evidence_supported(span, code, kb)]
        valid_context = []
        context_texts = context_texts or {}
        for context_row in row.get("context_evidence") or []:
            if not isinstance(context_row, dict):
                continue
            source_id = str(context_row.get("source_block_id") or "")
            quote = str(context_row.get("quote") or "").strip()
            source_text = context_texts.get(source_id)
            if source_text and is_substring(quote, source_text) and evidence_supported(quote, code, kb):
                valid_context.append({"source_block_id": source_id, "quote": quote})
        # Neighbor evidence helps a reviewer but cannot support an automatic
        # target-level disclosure label by itself.
        if status == "SUPPORTED" and not valid:
            status = "INSUFFICIENT"
        out[code] = {"status": status, "model_status": model_status,
                     "supported": status == "SUPPORTED", "evidence": valid,
                     "context_evidence": valid_context, "assessment_issue": ""}
    for code in duplicates:
        out[code] = {"status": "INSUFFICIENT", "model_status": "DUPLICATE",
                     "supported": False, "evidence": [], "context_evidence": [],
                     "assessment_issue": "duplicate candidate assessment; result is ambiguous"}
    return out


def route_disclosure_codes(text, codes, evidence_map, assessments, library_cards=None):
    """Chỉ để mã qua nhãn chính khi LLM, quote và cổng mã cùng xác nhận.

    Mã chưa đủ chứng cứ được giữ thành đề xuất chờ review; mâu thuẫn tường minh
    bị chặn khỏi nhãn chính và lưu riêng để người dùng hiểu quyết định.
    """
    accepted, pending, rejected, issues = [], [], [], []
    for code in codes:
        if "-" not in code:
            accepted.append(code)
            continue
        assessment = assessments.get(code, {})
        status = assessment.get("status", "INSUFFICIENT")
        requirement_ok, requirement_reason = library_evidence_gate(text, code, library_cards)
        has_quote = bool(assessment.get("evidence") and evidence_map.get(code))
        if status == "CONTRADICTED":
            rejected.append(code)
            issues.append(f"đã chặn {code}: candidate assessment đánh dấu mâu thuẫn với target")
        elif status == "PARTIAL":
            pending.append(code)
            issues.append(f"{code} chỉ liên quan một phần theo assessment; cần người duyệt")
        elif status != "SUPPORTED" or not has_quote or not requirement_ok:
            pending.append(code)
            if assessment.get("context_evidence") and not has_quote:
                source_ids = ", ".join(dict.fromkeys(
                    row["source_block_id"] for row in assessment["context_evidence"]))
                issues.append(f"context evidence found in adjacent block(s): {source_ids}; target still requires review")
            reason = requirement_reason if not requirement_ok else "LLM chưa xác nhận đủ evidence theo định nghĩa thư viện"
            issues.append(f"chuyển {code} sang đề xuất chờ review: {reason}")
        else:
            accepted.append(code)
    return accepted, pending, rejected, issues


def route_baseline_disclosure_codes(text, codes, evidence_map, library_cards=None):
    """Apply the same library-derived minimum evidence gate to baseline labels.

    The baseline has no per-code LLM assessment. A failed or missing gate therefore
    keeps the code as a review proposal instead of silently accepting it as a label.
    """
    accepted, pending, issues = [], [], []
    for code in codes:
        if "-" not in code:
            accepted.append(code)
            continue
        requirement_ok, requirement_reason = library_evidence_gate(text, code, library_cards)
        has_evidence = bool(evidence_map.get(code))
        if requirement_ok and has_evidence:
            accepted.append(code)
            continue
        pending.append(code)
        reason = requirement_reason if not requirement_ok \
            else "baseline không trích được evidence hợp lệ trong target"
        issues.append(f"chuyển {code} sang đề xuất chờ review: {reason}")
    return accepted, pending, issues


def code_assessment_report(candidates, assessments, text, scores, selected, pending, rejected, library_cards=None):
    """Readable per-code audit trail; baseline scores are rankings, not probabilities."""
    rows = []
    selected, pending, rejected = set(selected), set(pending), set(rejected)
    for candidate in candidates:
        code = candidate.get("gri_code") if isinstance(candidate, dict) else str(candidate)
        if not code:
            continue
        assessment = assessments.get(code, {})
        card = (library_cards or {}).get(code, {})
        gate_ok, gate_reason = library_evidence_gate(text, code, library_cards) if "-" in code else (True, "standard level")
        disposition = ("kept" if code in selected else "pending_review" if code in pending
                       else "blocked" if code in rejected else "not_selected")
        rows.append({
            "code": code,
            "model_status": assessment.get("model_status", "NO_ASSESSMENT"),
            "validated_status": assessment.get("status", "NO_ASSESSMENT"),
            "baseline_score_not_probability": round(float(scores.get(code, 0.0)), 4),
            "target_evidence": assessment.get("evidence", []),
            "context_evidence": assessment.get("context_evidence", []),
            "library_definition": card.get("description", ""),
            "library_reporting_requirements": card.get("reporting_requirements", []),
            "library_inclusion_cues": card.get("inclusion_cues", []),
            "library_exclusion_notes": card.get("exclusion_notes", []),
            "library_anti_confusion_note": card.get("library_anti_confusion_note", ""),
            "minimum_gate_passed": gate_ok,
            "minimum_gate_reason": gate_reason,
            "final_disposition": disposition,
        })
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- API dùng chung cho dòng lệnh và app
def read_blocks(source, name=""):
    """Đọc sheet Blocks (đường dẫn hoặc file tải lên) thành block record, giữ cả block chưa gán."""
    df = pd.read_excel(source, sheet_name="Blocks")
    for c in LABEL_COLS:
        if c not in df:
            df[c] = None
    df["is_environmental"] = None                  # bỏ qua nhãn cũ (nếu có) để model gán lại từ đầu
    blocks = blocks_to_records(df, name, labeled_only=False)
    by_doc = defaultdict(list)
    for b in blocks:
        by_doc[b["document_id"]].append(b)
    for rows in by_doc.values():
        for i, b in enumerate(rows):
            b["_prev"] = rows[i - 1]["target_text"] if i else ""
            b["_next"] = rows[i + 1]["target_text"] if i + 1 < len(rows) else ""
            b["_prev_block_id"] = rows[i - 1].get("block_id", rows[i - 1].get("sample_id", "")) if i else ""
            b["_next_block_id"] = (rows[i + 1].get("block_id", rows[i + 1].get("sample_id", ""))
                                   if i + 1 < len(rows) else "")
            b["_prev_page"] = rows[i - 1]["page"] if i else ""
            b["_next_page"] = rows[i + 1]["page"] if i + 1 < len(rows) else ""
    return blocks


KNOWLEDGE_VERSION = 10  # release-bound baseline features and LogisticRegression C


def prepare_knowledge(exclude_doc_ids=(), cache_dir=None, samples_path=None):
    """KB + baseline không rò rỉ validation/test.

    Mặc định: train-base sinh dự đoán OOF để fit Platt scaling trên calibration; sau đó
    classifier/KB production được refit trên train + calibration. Validation/test không được dùng.
    Khi truyền ``samples_path`` (unit test hoặc corpus riêng), dùng file đó làm training và
    không giả vờ calibration nếu không có split độc lập.
    Dựng lần đầu mất khoảng 2 phút; kết quả được lưu trong outputs/cache/ nên các lần sau chỉ mất vài giây."""
    production_split = samples_path is None and F_TRAIN.exists()
    samples_path = Path(F_TRAIN if production_split else (samples_path or F_SAMPLES))
    if not samples_path.exists():
        raise FileNotFoundError(f"Không thấy {samples_path}. Dựng lại dữ liệu và split trước khi chạy app")
    records = [r for r in read_jsonl(samples_path) if r.get("is_environmental") is not None]
    calibration_records = ([r for r in read_jsonl(F_CALIBRATION) if r.get("is_environmental") is not None]
                           if production_split and F_CALIBRATION.exists() else [])
    assert_no_external_holdout_records(records, str(samples_path))
    assert_no_external_holdout_records(calibration_records, str(F_CALIBRATION))
    exclude = set(exclude_doc_ids) & {r["document_id"] for r in records}
    exclude |= set(exclude_doc_ids) & {r["document_id"] for r in calibration_records}
    fs, fk = samples_path.stat(), F_STANDARDS.stat()
    contrast_fingerprint = None
    if F_CONTRASTS.exists():
        fcontrast = F_CONTRASTS.stat()
        contrast_fingerprint = [fcontrast.st_size, fcontrast.st_mtime_ns]
    cal_fingerprint = None
    if calibration_records:
        fc = F_CALIBRATION.stat(); cal_fingerprint = [fc.st_size, fc.st_mtime_ns]
    report_fingerprint = None
    if F_BASELINE_REPORT.exists():
        fr = F_BASELINE_REPORT.stat(); report_fingerprint = [fr.st_size, fr.st_mtime_ns]
    queue_fingerprint = None
    if F_RARE_LABEL_QUEUE.exists():
        fq = F_RARE_LABEL_QUEUE.stat(); queue_fingerprint = [fq.st_size, fq.st_mtime_ns]
    key = json.dumps([KNOWLEDGE_VERSION, str(samples_path.resolve()), fs.st_size, fs.st_mtime_ns,
                      fk.st_size, fk.st_mtime_ns, contrast_fingerprint, cal_fingerprint,
                      report_fingerprint, queue_fingerprint, sorted(exclude)])
    f_cache = Path(cache_dir or OUT / "cache") / f"knowledge_{hashlib.sha1(key.encode()).hexdigest()[:16]}.pkl"
    if f_cache.exists():
        try:
            with open(f_cache, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass  # cache hỏng -> dựng lại

    pool = [r for r in records if r["document_id"] not in exclude]
    calibration_pool = [r for r in calibration_records if r["document_id"] not in exclude]
    training_pool = pool + calibration_pool
    from vigri.common import load_standards
    standards = load_standards()
    active_codes = {s["gri_code"] for s in standards}
    outside = sorted({code for r in training_pool for code in r.get("labels", [])} - active_codes)
    if outside:
        raise ValueError(f"Corpus có nhãn ngoài taxonomy ViGRI runtime: {outside}")
    cards = build_cards(standards, training_pool)
    observed_counts = Counter(code for r in training_pool for code in r["labels"])
    zero_shot_codes = {s["gri_code"] for s in standards if observed_counts[s["gri_code"]] == 0}
    baseline_options = _saved_baseline_options() if production_split else {}
    baseline = fit_baseline(pool, **baseline_options)
    if calibration_pool:
        fit_calibration(baseline, calibration_pool)
        fitted_calibration = baseline["calibration"]
        baseline = fit_baseline(training_pool, **baseline_options)
        baseline["calibration"] = fitted_calibration
    decision_thresholds = {}
    threshold_report = F_BASELINE_REPORT
    if production_split and threshold_report.exists():
        try:
            saved = json.loads(threshold_report.read_text(encoding="utf-8"))
            candidate = saved.get("thresholds", {}).get("disclosure_per_label", {})
            if set(candidate) == set(baseline["classes"]):
                decision_thresholds = {c: float(v) for c, v in candidate.items()}
        except (OSError, ValueError, TypeError):
            pass
    contrasts = json.loads(F_CONTRASTS.read_text(encoding="utf-8")) if F_CONTRASTS.exists() else []
    know = {"pool_size": len(training_pool), "calibration_size": len(calibration_pool),
            "cards": cards, "kb": kb_from_cards(cards, contrasts), "model": baseline,
            "decision_thresholds": decision_thresholds,
            "valid_standards": {s["standard"] for s in standards},
            "valid_codes": active_codes,
            "label_support": dict(observed_counts), "zero_shot_codes": zero_shot_codes}
    try:
        f_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = f_cache.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(know, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(f_cache)
    except OSError:
        pass  # không ghi được cache thì vẫn chạy bình thường
    return know


def filter_blocks(blocks, know, env_threshold=ENV_DECISION_THRESHOLD):
    """Lọc môi trường: block có baseline p_env >= ngưỡng hoặc có từ khóa môi trường."""
    p_env, _ = predict_baseline(know["model"], blocks) if blocks else ([], None)
    kept = []
    env_cal = (know["model"].get("calibration") or {}).get("environment")
    calibrated_env = env_cal.transform(p_env) if env_cal else p_env
    for b, pe, pe_cal in zip(blocks, p_env, calibrated_env):
        kw = [k for k in ENV_KEYWORDS if k in norm_text(b["target_text"])]
        b["_p_env"], b["_p_env_calibrated"] = float(pe), float(pe_cal)
        b["_keywords"], b["_quality"] = kw, text_quality(b["target_text"])
        forced_level, forced_reason = deterministic_short_block_level(b)
        if not forced_level and (business_only_non_environmental(b["target_text"])
                                 or social_work_environment_only(b["target_text"])):
            forced_level, forced_reason = "NONE", "B0: ngữ cảnh kinh doanh, không có bằng chứng môi trường"
        b["_forced_level"], b["_forced_reason"] = forced_level, forced_reason
        if forced_level:
            b["_env"] = forced_level != "NONE"
            if b["_env"]:
                kept.append(b)
            continue
        # Các từ đơn "môi trường", "xanh", "bền vững" xuất hiện dày trong ngữ cảnh
        # kinh doanh/nơi làm việc; không đủ mạnh để override xác suất của bộ lọc.
        strong_kw = [k for k in kw if k not in ("môi trường", "xanh", "bền vững")]
        # Material quantities in raw inputs (e.g. tonnes of agricultural or food
        # materials) are a narrow GRI 301-1 signal. The business-only guard above
        # still removes commercial quantities before this override can run.
        b["_env"] = bool(pe >= env_threshold or strong_kw or has_environmental_measurement(b["target_text"])
                        or mentions_material_quantity(b["target_text"]))
        if b["_env"]:
            kept.append(b)
    return kept


def prepare_blocks(kept, know, fuse_baseline=3):
    """Candidate (retriever phân cấp + tối đa fuse_baseline nhãn baseline) cho từng block môi trường;
    trả {block_id: bản ghi block}."""
    rows = [{**{x: b[x] for x in ["document_id", "page", "chapter", "section_title", "subsection_title",
                                  "content_type", "target_text"]},
             "sample_id": b["sample_id"], "block_id": b["sample_id"], "previous_text": b.get("_prev", ""),
             "next_text": b.get("_next", "")}
            for b in kept]
    if not rows:
        return {}
    if RETRIEVAL_POLICY["retrieval_type"] == "flat_top_k":
        retrieved = retrieve(rows, know["cards"], top_k=RETRIEVAL_POLICY["retriever_k"])
    else:
        retrieved = retrieve_hierarchical(
            rows, know["cards"], score_floor=RETRIEVAL_POLICY["score_floor"],
            relative_threshold=RETRIEVAL_POLICY["relative_threshold"],
            max_standards=RETRIEVAL_POLICY["max_standards"],
            global_hedge=RETRIEVAL_POLICY["global_hedge"],
            max_candidates=RETRIEVAL_POLICY["max_candidates"])
    retr = {r["sample_id"]: r["candidates"] for r in retrieved}
    s_env, s_P = predict_baseline(know["model"], rows)
    env_cal = (know["model"].get("calibration") or {}).get("environment")
    s_env_cal = env_cal.transform(s_env) if env_cal else s_env
    for r, pe, pe_cal, prob in zip(rows, s_env, s_env_cal, s_P):
        r["_p_env"] = float(pe)
        r["_p_env_calibrated"] = float(pe_cal)
        r["_scores"] = {c: float(v) for c, v in zip(know["model"]["classes"], prob)}
        r["_label_thresholds"] = know.get("decision_thresholds", {})
        r["_cands"] = fuse_candidates(retr[r["sample_id"]], r["_scores"], fuse_baseline,
                                         min_score=BASELINE_CANDIDATE_MIN_SCORE)
    return {r["block_id"]: r for r in rows}


def baseline_label(r):
    ranked = sorted(r["_scores"].items(), key=lambda x: -x[1])
    top = ranked[0] if ranked else (None, 0.0)
    if r["_p_env"] < ENV_DECISION_THRESHOLD:
        return "NONE", [], "YES", 1 - r["_p_env"], "baseline", []
    thresholds = r.get("_label_thresholds") or {}
    disclosures = [code for code, score in ranked if score >= thresholds.get(code, DISCLOSURE_THRESHOLD)]
    if disclosures:
        return "DISCLOSURE", disclosures, "YES", min(r["_scores"][c] for c in disclosures), "baseline", []
    if top[1] >= STANDARD_THRESHOLD:
        return "STANDARD", [to_standard(top[0])], "UNCERTAIN", top[1], "baseline", []
    return "ENV", [], "UNCERTAIN", r["_p_env"], "baseline", []


def operational_confidence(level, codes, raw_confidence, record, source, decision, has_evidence, issues):
    """Điểm vận hành thận trọng, không giả làm xác suất đã hiệu chuẩn.

    LLM confidence là tự đánh giá sinh văn bản; xác suất LR cũng chưa được calibrate trên
    gold set độc lập. Vì vậy điểm hiển thị kết hợp hai tín hiệu, agreement/evidence, luôn
    cắm trần dưới 0.9 và hạ mạnh khi hậu kiểm phát hiện vấn đề.
    """
    raw = min(max(float(raw_confidence), 0.0), 1.0)
    scores = record.get("_scores") or {}
    top_code, top_score = max(scores.items(), key=lambda x: x[1]) if scores else (None, 0.0)
    p_env = min(max(float(record.get("_p_env_calibrated", record.get("_p_env", 0.5))), 0.0), 1.0)
    if level == "DISCLOSURE" and codes:
        support = min(float(scores.get(c, 0.0)) for c in codes)
        agreement = bool(top_code and to_standard(top_code) in {to_standard(c) for c in codes})
    elif level == "STANDARD" and codes:
        branch = {to_standard(c) for c in codes}
        support = max((float(v) for c, v in scores.items() if to_standard(c) in branch), default=0.0)
        agreement = bool(top_code and to_standard(top_code) in branch)
    elif level == "ENV":
        support = p_env * (1.0 - top_score)
        agreement = p_env >= ENV_DECISION_THRESHOLD and top_score < DISCLOSURE_THRESHOLD
    else:
        support = 1.0 - p_env
        agreement = p_env < ENV_DECISION_THRESHOLD

    # Baseline và LLM đều chưa calibrated; LLM raw chỉ chiếm 35% để tránh tự tin ảo.
    score = 0.35 * raw + 0.45 * support + 0.10 * float(agreement) + 0.10 * float(has_evidence)
    score = min(score, MAX_UNCALIBRATED_CONFIDENCE)
    if str(decision).upper() == "UNCERTAIN":
        score = min(score, 0.49)
    if _review_required(issues):
        score = min(score, 0.59)
    return round(max(score, 0.01), 2), round(raw, 2)


def _review_required(issues, zero_shot=False):
    """Only route label-integrity risks to the mandatory human queue.

    Low confidence, abstention, OCR quality, and multi-label complexity remain
    visible as recommendations. They do not by themselves invalidate an
    otherwise evidence-backed proposal.
    """
    if zero_shot:
        return True
    hard_risk_markers = (
        "llm không trả kết quả",
        "mã con không khớp standard",
        "tự mâu thuẫn",
        "cổng heuristic chưa xác nhận",
        "chưa có cổng chuyên biệt cho mã",
        "candidate-wise verifier",
        "có thể mâu thuẫn với",
        "đoạn không có từ khóa của nhánh",
        "nhãn zero-shot không có positive sample",
        "nhãn ít positive sample trong knowledge pool",
    )
    return any(marker in str(issue).casefold() for issue in (issues or ())
               for marker in hard_risk_markers)


def review_tier(issues, confidence, zero_shot=False):
    """Return REQUIRED, RECOMMENDED, or NOT_FLAGGED; score is not P(correct)."""
    if _review_required(issues, zero_shot):
        return "REQUIRED"
    if issues or float(confidence) < LOW_CONFIDENCE or zero_shot:
        return "RECOMMENDED"
    return "NOT_FLAGGED"


def mixed_table_review_issue(content_type, text, codes, library_cards=None):
    """Flag a coded table block when its flattened target mixes disclosure domains."""
    if not str(content_type or "").casefold().startswith("table") or not codes:
        return None
    if library_cards:
        cards = library_cards
    else:
        from vigri.common import load_standards
        cards = {row["gri_code"]: row for row in load_standards()}
    domains = [standard for standard in sorted({
        card.get("standard") for card in cards.values() if card.get("standard")})
        if topic_supported(text, standard, cards)]
    if len(domains) < 2:
        return None
    return ("bảng OCR gộp nhiều nhóm chỉ tiêu (" + ", ".join(domains)
            + "); cần review mã theo từng hàng/header")


def review_priority(score, needs_review=False, zero_shot=False):
    """Chuyển score chưa calibration thành chính sách duyệt dễ hiểu.

    Không gọi đây là xác suất. Zero-shot, cảnh báo hậu kiểm hoặc score
    dưới 0,60 luôn phải được chuyên gia duyệt.
    """
    if zero_shot or needs_review or float(score) < LOW_CONFIDENCE:
        return "Cao"
    if float(score) < 0.80:
        return "Trung bình"
    return "Thấp"


def _evidence_candidates(text):
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


def _card_cues(kb, code):
    """Cue của disclosure hoặc toàn bộ disclosure trong cùng nhánh STANDARD."""
    cards = kb.get("cards", {})
    relevant = [card for c, card in cards.items() if c == code or ("-" not in code and to_standard(c) == code)]
    return [norm_text(x) for card in relevant for x in card.get("inclusion_cues", []) if norm_text(x)]


def _cue_matches(text, cue):
    """Khớp cue theo cụm hoặc theo tập token để chịu được đảo trật tự từ tiếng Việt.

    Chỉ cho fuzzy match khi có ít nhất hai token nội dung và yêu cầu tối thiểu 2/3 token;
    nhờ đó ``phế liệu được tái sử dụng`` khớp ``tái sử dụng phế liệu`` nhưng một từ
    chung như ``môi trường`` không đủ để chứng minh một disclosure cụ thể.
    """
    t, c = norm_text(text), norm_text(cue)
    if not c:
        return False
    if c in t:
        return True
    stop = {"và", "hoặc", "các", "của", "trong", "theo", "được", "về", "cho", "tại"}
    cue_tokens = {x for x in re.findall(r"\w+", c) if x not in stop and len(x) > 1}
    if len(cue_tokens) < 2:
        return False
    text_tokens = set(re.findall(r"\w+", t))
    hits = len(cue_tokens & text_tokens)
    return hits >= 2 and hits / len(cue_tokens) >= 2 / 3


def evidence_supported(text, code, kb):
    """Evidence nguyên văn phải có cue của mã hoặc ít nhất tín hiệu của đúng nhánh.

    Nhánh là hàng rào tối thiểu cho evidence do LLM trích chính xác từ target. Riêng
    fallback tự động trong ``best_evidence`` vẫn bắt buộc cue cụ thể để không biến mọi
    câu về nước thành bằng chứng cho một disclosure nước bất kỳ.
    """
    t = norm_text(text)
    cues = _card_cues(kb, code)
    return any(_cue_matches(t, cue) for cue in cues) or topic_supported(text, code)


def target_environmental_signal(text):
    """Tín hiệu môi trường nằm trong target, không dùng section/chapter để tự nâng nhãn."""
    t = norm_text(text)
    direct = [k for k in ENV_KEYWORDS if k not in ("xanh", "bền vững")]
    return any(k in t for k in direct) or any(topic_supported(text, f"GRI 30{i}") for i in range(1, 9))


def best_evidence(text, code, kb, allow_topic=False):
    """Fallback extractive chỉ trả câu có tín hiệu thật; tuyệt đối không trả câu score=0.

    Baseline không sinh evidence nên được phép trích câu có tín hiệu đúng nhánh. LLM đã
    được yêu cầu trả evidence; nếu vi phạm schema thì fallback phải khắt khe hơn và cần
    cue disclosure cụ thể.
    """
    cues = _card_cues(kb, code)
    parts = _evidence_candidates(text)
    if not parts:
        return []
    def score(sentence):
        cue_score = sum(2 for cue in cues if _cue_matches(sentence, cue))
        return cue_score or int((allow_topic or not cues) and topic_supported(sentence, code))
    best = max(parts, key=score)
    return [best] if score(best) > 0 else []


def extract_evidence(item, text, codes, kb, level, allow_topic_fallback=False):
    """Chỉ nhận trích dẫn nằm trong target và có tín hiệu cho nhãn; thiếu thì fallback an toàn."""
    raw = item.get("evidence") if isinstance(item, dict) else {}
    raw = raw if isinstance(raw, dict) else {}
    targets = codes if codes else (["ENV"] if level == "ENV" else [])
    out, issues = {}, []
    for code in targets:
        spans = raw.get(code, [])
        spans = [spans] if isinstance(spans, str) else spans if isinstance(spans, list) else []
        exact = [str(s).strip() for s in spans if isinstance(s, str) and is_substring(s, text)]
        valid = [s for s in exact if code == "ENV" or evidence_supported(s, code, kb)]
        if exact and not valid:
            issues.append(f"evidence nguyên văn không chứng minh {code}")
        if not valid:
            valid = best_evidence(text, code, kb, allow_topic=allow_topic_fallback)
            if valid:
                issues.append(f"thiếu evidence hợp lệ cho {code}; dùng trích xuất fallback")
            else:
                issues.append(f"không có evidence hợp lệ trong target cho {code}")
        if valid:
            out[code] = valid
    return out, issues


def label_block(b, r, know, model=None, use_llm=True, cache_dir=None, include_debug=False,
                runtime_config=None):
    """Gán nhãn cả block (r = bản ghi từ prepare_blocks). Trả về dict nhãn (đã hậu kiểm, có cờ cần duyệt)."""
    if not r:
        return None
    model = model or DEFAULT_MODEL
    forced_level = b.get("_forced_level")
    if forced_level:
        forced_env = forced_level == "ENV"
        forced_text = r["target_text"]
        return {
            "document_id": r["document_id"], "block_id": r["block_id"], "page": r["page"], "chapter": r["chapter"],
            "section": r["section_title"], "subsection": r["subsection_title"], "content_type": r["content_type"],
            "text": forced_text, "is_environmental": forced_env, "label_level": forced_level, "gri_codes": "",
            "gri_standard": "", "gri_disclosure": "",
            "evidence": f"ENV: «{forced_text}»" if forced_env else "",
            "confidence": MAX_UNCALIBRATED_CONFIDENCE, "raw_confidence": None,
            "confidence_method": "deterministic_guard_v1", "source": "deterministic_guard",
            "structured_output_attempts": 0, "structured_output_failures": [],
            "review_priority": "Thấp",
            "review_tier": "NOT_FLAGGED", "review_required": False, "review_recommended": False,
            "reason": b.get("_forced_reason") or "luật bảo vệ block ngắn",
            "candidates": "", "review_codes": "", "rejected_codes": "",
            "review_status": "NO_REVIEW_FLAG", "needs_review": False,
            "review_recommended": False, "review_reason": "", "note": "",
        }
    it, cands = None, []
    raw_model_output = None
    structured_output_attempts, structured_output_failures = 0, []
    if use_llm:
        cands = block_candidates([r["_cands"]])
        cache_dir = Path(cache_dir or OUT / "llm_raw_blocks")
        prompt = build_block_prompt(b, cands, know["kb"], b.get("_prev", ""), b.get("_next", ""))
        context_ids = [b.get("_prev_block_id"), b.get("_next_block_id")]
        output_schema = block_output_schema(b["sample_id"], cands, context_ids)
        for tag in ("", "_retry"):                  # JSON hỏng/thiếu -> hỏi lại một lần
            name = b["sample_id"] + tag
            structured_output_attempts += 1
            try:
                call_kwargs = {"prompt_path": cache_dir / f"{name}.prompt.txt",
                               "json_mode": output_schema}
                if runtime_config is not None:
                    call_kwargs["runtime_config"] = runtime_config
                text = cached_call(prompt, cache_dir / f"{name}.json", model, **call_kwargs)
                raw_model_output = text
                out = extract_json(text)
            except Exception as e:
                print(f"{name}: lỗi {e}")
                structured_output_failures.append(f"{type(e).__name__}: {str(e)[:240]}")
                continue
            if isinstance(out, dict) and "level" in out:
                it = out
                break
            structured_output_failures.append("SchemaError: response không phải object có trường level")
    if not use_llm:
        lvl, codes, dec, conf, why, issues = baseline_label(r)
        source = "baseline"
    elif it is None:
        lvl, codes, dec, conf, _, issues = baseline_label(r)
        why, dec, issues, source = "LLM không trả kết quả -> dùng baseline", "UNCERTAIN", \
            ["LLM không trả kết quả block này"], "baseline"
    else:
        lvl, codes, dec, conf, why, issues = validate_block(
            it, set(cands), know["valid_standards"], know["valid_codes"])
        source = f"llm:{model}"
    issues = list(issues)
    text = r["target_text"]
    if source.startswith("llm") and isinstance(it, dict):
        selected_standards = {f"GRI {m}" for value in it.get("selected_standards", [])
                              if isinstance(value, str)
                              for m in re.findall(r"30[1-8]", value)}
        output_standards = {to_standard(code) for code in codes}
        missing_parents = output_standards - selected_standards
        if missing_parents:
            issues.append("cần review: mã con không khớp standard LLM đã chọn: " +
                          ", ".join(sorted(missing_parents)))
    context_texts = {}
    if b.get("_prev_block_id") and b.get("_prev"):
        context_texts[str(b["_prev_block_id"])] = b["_prev"]
    if b.get("_next_block_id") and b.get("_next"):
        context_texts[str(b["_next_block_id"])] = b["_next"]
    assessments = validated_candidate_assessments(
        it or {}, set(cands), text, know["kb"], context_texts=context_texts)
    for code, assessment in assessments.items():
        if assessment.get("assessment_issue"):
            issues.append(f"{code}: {assessment['assessment_issue']}")
    pending_codes, rejected_codes = [], []
    evidence_map, evidence_issues = extract_evidence(
        it or {}, text, codes, know["kb"], lvl, allow_topic_fallback=not source.startswith("llm"))
    if source.startswith("llm"):
        issues.extend(evidence_issues)
        # A verbatim target span can fail a narrow heuristic even when the
        # model's label may be valid. Preserve that candidate label for review;
        # never preserve a quote that is absent from the target.
        raw_evidence = it.get("evidence", {}) if isinstance(it, dict) else {}
        raw_evidence = raw_evidence if isinstance(raw_evidence, dict) else {}
        for code in codes:
            if "-" not in code or code in evidence_map:
                continue
            spans = raw_evidence.get(code, [])
            spans = [spans] if isinstance(spans, str) else spans if isinstance(spans, list) else []
            exact = [str(span).strip() for span in spans
                     if isinstance(span, str) and is_substring(span, text)]
            if exact:
                evidence_map[code] = exact[:2]
                issues.append(f"cần review: evidence nguyên văn khớp target nhưng cổng heuristic chưa xác nhận {code}; giữ nhãn tạm thời")
    if codes:
        supported = [code for code in codes if code in evidence_map]
        dropped = [code for code in codes if code not in evidence_map]
        if dropped:
            issues.append("đã loại nhãn không có evidence hợp lệ: " + ", ".join(dropped))
        if supported:
            codes = supported
            evidence_map = {code: evidence_map[code] for code in codes}
            lvl = "DISCLOSURE" if any("-" in code for code in codes) else "STANDARD"
        else:
            branches = list(dict.fromkeys(to_standard(code) for code in dropped
                                          if evidence_supported(text, to_standard(code), know["kb"])))
            if branches:
                lvl, codes = "STANDARD", branches
                evidence_map = {code: best_evidence(text, code, know["kb"], allow_topic=True) for code in codes}
                evidence_map = {code: spans for code, spans in evidence_map.items() if spans}
                issues.append("đã hạ về nhánh GRI vì target không đủ bằng chứng disclosure")
            elif target_environmental_signal(text):
                lvl, codes, evidence_map = "ENV", [], {"ENV": [text]}
                issues.append("đã hạ về ENV vì target chỉ có tín hiệu môi trường chung")
            else:
                lvl, codes, evidence_map = "NONE", [], {}
                issues.append("đã hạ về NONE vì target không có bằng chứng môi trường")
    if source == "baseline" and codes:
        codes, pending_codes, baseline_gate_issues = route_baseline_disclosure_codes(
            text, codes, evidence_map, know["kb"]["cards"])
        issues.extend(baseline_gate_issues)
        for code in pending_codes:
            evidence_map.pop(code, None)
        if pending_codes:
            if codes:
                lvl = "DISCLOSURE" if any("-" in code for code in codes) else "STANDARD"
            else:
                lvl = "ENV" if target_environmental_signal(text) else "NONE"
                evidence_map = {"ENV": [text]} if lvl == "ENV" else {}
        evidence_map = {code: spans for code, spans in evidence_map.items()
                        if code in codes or code == "ENV"}
    # Mã disclosure chỉ vào nhãn chính khi assessment, quote và cổng mã cùng đạt.
    # Thiếu chứng cứ -> đề xuất chờ review; mâu thuẫn rõ -> chặn khỏi nhãn chính.
    if codes and source.startswith("llm"):
        codes, pending_codes, rejected_codes, route_issues = route_disclosure_codes(
            text, codes, evidence_map, assessments, know["kb"]["cards"])
        issues.extend(route_issues)
        for code in pending_codes + rejected_codes:
            evidence_map.pop(code, None)
        if not codes and (pending_codes or rejected_codes):
            lvl = "ENV" if target_environmental_signal(text) else "NONE"
            evidence_map = {"ENV": [text]} if lvl == "ENV" else {}
        elif codes:
            lvl = "DISCLOSURE" if any("-" in code for code in codes) else "STANDARD"
            evidence_map = {code: spans for code, spans in evidence_map.items()
                            if code in codes or code == "ENV"}
    elif lvl == "ENV" and not target_environmental_signal(text):
        lvl, evidence_map = "NONE", {}
        issues.append("đã hạ ENV về NONE vì tín hiệu môi trường chỉ đến từ context/model")
    # Candidate-wise one-vs-rest nằm trong cùng response LLM. Chỉ phục hồi khi assessment
    # khẳng định độc lập, evidence hợp lệ và deterministic disclosure gate cùng đồng ý.
    if source.startswith("llm") and assessments:
        for code in [c for c in cands if c in assessments and assessments[c]["status"] == "SUPPORTED"]:
            if code in codes or sum("candidate-wise verifier" in issue for issue in issues) >= MAX_RECOVERED_DISCLOSURES:
                continue
            spans = assessments[code]["evidence"]
            requirements_ok, requirement_reason = library_evidence_gate(text, code, know["kb"]["cards"])
            if not spans:
                continue
            if code not in pending_codes:
                pending_codes.append(code)
            if requirements_ok and "chưa có cổng chuyên biệt" not in requirement_reason:
                issues.append(f"candidate-wise verifier đề xuất {code}; chờ người duyệt")
            else:
                issues.append(f"candidate-wise verifier đề xuất {code}; cổng riêng: {requirement_reason}; chờ người duyệt")
        contradicted = [c for c in codes if c in assessments and assessments[c]["status"] == "CONTRADICTED"]
        if contradicted:
            issues.append("LLM tự mâu thuẫn giữa nhãn cuối và candidate assessment: " + ", ".join(contradicted))
    if source.startswith("llm"):
        for code, assessment in assessments.items():
            if (assessment.get("status") == "PARTIAL" and code not in codes
                    and code not in pending_codes and code not in rejected_codes):
                pending_codes.append(code)
                issues.append(f"{code} chỉ liên quan một phần theo assessment; cần người duyệt")
            if (assessment.get("context_evidence") and not assessment.get("evidence")
                    and code not in codes and code not in pending_codes and code not in rejected_codes):
                pending_codes.append(code)
                source_ids = ", ".join(dict.fromkeys(
                    row["source_block_id"] for row in assessment["context_evidence"]))
                issues.append(f"{code} chỉ có context evidence ở block {source_ids}; target hiện tại cần review")
    top = max(r["_scores"].items(), key=lambda x: x[1]) if r["_scores"] else (None, 0.0)
    promote_threshold = (r.get("_label_thresholds") or {}).get(top[0], DISCLOSURE_THRESHOLD)
    if source.startswith("llm") and lvl in ("ENV", "STANDARD") and top[0] in set(cands) and \
            assessments.get(top[0], {}).get("status") == "SUPPORTED" and \
            assessments.get(top[0], {}).get("evidence") and \
            top[1] >= promote_threshold:
        promoted_evidence = best_evidence(text, top[0], know["kb"])
        requirements_ok, _ = library_evidence_gate(text, top[0], know["kb"]["cards"])
        if promoted_evidence and requirements_ok:
            if top[0] not in pending_codes and top[0] not in codes:
                pending_codes.append(top[0])
            issues = [i for i in issues if i != "không có evidence hợp lệ trong target cho ENV"]
            issues.append(f"baseline mạnh đề xuất {top[0]} ({top[1]:.2f}); chờ người duyệt")
    # Một block có thể đồng thời công bố nhiều disclosure, kể cả cùng một Standard.
    # Xét từng candidate thay vì chỉ top-1; mỗi mã vẫn phải qua ba cổng độc lập:
    # baseline rất mạnh, rule disclosure và evidence nguyên văn. Mọi mã phục hồi đều bắt buộc duyệt.
    if source.startswith("llm") and lvl == "DISCLOSURE":
        recovered = 0
        candidate_set = set(cands)
        ranked = sorted(r["_scores"].items(), key=lambda item: (-item[1], item[0]))
        for candidate_code, candidate_score in ranked:
            if recovered >= MAX_RECOVERED_DISCLOSURES:
                break
            per_label = (r.get("_label_thresholds") or {}).get(candidate_code, DISCLOSURE_THRESHOLD)
            recovery_threshold = max(ADDITIONAL_DISCLOSURE_THRESHOLD, per_label)
            assessment = assessments.get(candidate_code, {})
            # Baseline recovery may restore an LLM omission, but it must obey
            # the same independent status/evidence gates as the original output.
            if (candidate_code in codes or candidate_code not in candidate_set
                    or candidate_score < recovery_threshold
                    or assessment.get("status") != "SUPPORTED"
                    or not assessment.get("evidence")):
                continue
            recovered_evidence = best_evidence(text, candidate_code, know["kb"])
            requirements_ok, _ = library_evidence_gate(text, candidate_code, know["kb"]["cards"])
            if not recovered_evidence or not requirements_ok:
                continue
            if candidate_code not in pending_codes:
                pending_codes.append(candidate_code)
            recovered += 1
            issues.append(f"baseline phục hồi đề xuất {candidate_code} ({candidate_score:.2f}); chờ người duyệt")
    if dec == "UNCERTAIN":
        issues.append("model không chắc chắn" if source.startswith("llm") else
                      "baseline chưa đủ tín hiệu để tự xác nhận")
    if conf < LOW_CONFIDENCE:
        issues.append(f"độ tin cậy thô thấp ({conf:.2f})")
    if source.startswith("llm") and top[1] >= 0.7 and r["_p_env"] >= 0.5 and \
            to_standard(top[0]) not in {to_standard(c) for c in codes}:
        issues.append(f"baseline nghiêng về {top[0]} ({top[1]:.2f})")
    if source.startswith("llm") and codes and is_commitment(text):
        issues.append(f"cần review: tín hiệu cam kết/mục tiêu có thể mâu thuẫn với {', '.join(codes)}; giữ nhãn tạm thời")
    if business_only_non_environmental(text) or social_work_environment_only(text):
        if lvl != "NONE":
            issues.append("đã hạ về NONE theo B0: ngữ cảnh kinh doanh/xã hội/môi trường làm việc")
        lvl, codes, evidence_map = "NONE", [], {}
    ctx = f"{r.get('section_title', '')} {r.get('subsection_title', '')}"
    if source.startswith("llm"):
        for c in codes:
            if topic_mismatch(text, c, ctx):
                issues.append(f"đoạn không có từ khóa của nhánh {to_standard(c)}")
    q = text_quality(text)
    if q:
        issues.append(q)
    # Proposed/recovered codes remain proposals until an explicit reviewer decision.
    if not codes and pending_codes and lvl not in ("STANDARD", "DISCLOSURE"):
        lvl = "ENV" if target_environmental_signal(text) else "NONE"
        evidence_map = {"ENV": [text]} if lvl == "ENV" else {}
    env = lvl != "NONE"
    discl = [c for c in codes if "-" in c]
    mixed_table_issue = mixed_table_review_issue(r.get("content_type"), text, discl, know["kb"]["cards"])
    if mixed_table_issue:
        issues.append(mixed_table_issue)
    if len(discl) > 1:
        issues.append("kết quả đa nhãn bắt buộc người duyệt từng mã và evidence")
    low_support = sorted(c for c in discl if 0 < int(know.get("label_support", {}).get(c, 0)) < 10)
    if low_support:
        issues.append("nhãn ít positive sample trong knowledge pool: " + ", ".join(low_support))
    zero_shot_selected = sorted(set(discl) & set(know.get("zero_shot_codes", ())))
    if zero_shot_selected:
        issues.append("nhãn zero-shot không có positive sample trong knowledge pool: "
                      + ", ".join(zero_shot_selected))
    calibrated_conf, raw_conf = operational_confidence(
        lvl, codes, conf, r, source, dec, bool(evidence_map), issues)
    if calibrated_conf < LOW_CONFIDENCE:
        issues.append(f"điểm tin cậy vận hành thấp ({calibrated_conf:.2f})")
    final_issues = list(dict.fromkeys(issues))
    post_actions = [i for i in final_issues if i.startswith("đã ")]
    final_reason = why + ((" | Hậu kiểm: " + "; ".join(post_actions)) if post_actions else "")
    tier = review_tier(final_issues, calibrated_conf, bool(zero_shot_selected))
    priority = review_priority(calibrated_conf, tier == "REQUIRED", bool(zero_shot_selected))
    code_assessments = code_assessment_report(
        cands, assessments, text, r.get("_scores", {}), codes, pending_codes, rejected_codes,
        know["kb"]["cards"])
    result = {
        "document_id": r["document_id"], "block_id": r["block_id"], "page": r["page"], "chapter": r["chapter"],
        "section": r["section_title"], "subsection": r["subsection_title"], "content_type": r["content_type"],
        "text": text, "is_environmental": env, "label_level": lvl, "gri_codes": "; ".join(codes),
        "gri_standard": "; ".join(dict.fromkeys(map(to_standard, codes))), "gri_disclosure": "; ".join(discl),
        "evidence": "\n".join(f"{c}: " + " | ".join(f"«{s}»" for s in spans)
                              for c, spans in evidence_map.items()),
        "confidence": calibrated_conf, "raw_confidence": raw_conf,
        "confidence_method": "risk_ranking_score_v2_not_probability", "source": source, "reason": final_reason,
        "structured_output_attempts": structured_output_attempts,
        "structured_output_failures": structured_output_failures,
        "review_priority": priority,
        "review_tier": tier, "review_required": tier == "REQUIRED",
        "candidates": "; ".join(c["gri_code"] for c in r["_cands"]),
        "review_codes": "; ".join(pending_codes),
        "rejected_codes": "; ".join(rejected_codes),
        "review_status": {"REQUIRED": "REVIEW_REQUIRED", "RECOMMENDED": "REVIEW_RECOMMENDED",
                           "NOT_FLAGGED": "NO_REVIEW_FLAG"}[tier],
        "code_assessments": code_assessments,
        # Keep the legacy quality gate conservative: both required and recommended
        # rows stay excluded/down-weighted by downstream dataset builders.
        "needs_review": tier != "NOT_FLAGGED", "review_recommended": tier == "RECOMMENDED",
        "review_reason": "; ".join(final_issues), "note": "",
    }
    if include_debug:
        result["_raw_model_output"] = raw_model_output
    return result


def block_labels(blocks, label_df, label):
    """6 cột nhãn mức block (đúng định dạng nhóm) cho MỌI block của file, kể cả block không qua lọc môi trường."""
    out = {}
    for r in (label_df.to_dict("records") if len(label_df) else []):
        out[r["block_id"]] = {
            "is_environmental": bool(r["is_environmental"]), "gri_standard": r["gri_standard"],
            "gri_disclosure": r["gri_disclosure"], "evidence": r["evidence"], "needs_review": bool(r["needs_review"]),
            "review_tier": r.get("review_tier", "NOT_FLAGGED"),
            "note": f"Model gán tự động ({label}) - "
                    + ("bắt buộc review" if r.get("review_tier") == "REQUIRED" else
                       "khuyến nghị review" if r.get("review_tier") == "RECOMMENDED" else
                       "không có cờ review theo luật hiện tại")
                    + (f"; Mã chờ review: {r.get('review_codes')}" if r.get("review_codes") else "")
                    + (f"; Mã bị chặn: {r.get('rejected_codes')}" if r.get("rejected_codes") else "")
                    + (f"; {r['review_reason']}" if r["review_reason"] else "")}
    for b in blocks:
        if b["sample_id"] in out:
            continue
        if b.get("_env"):  # qua lọc nhưng chưa gửi gán nhãn (giới hạn số block khi chạy thử): để trống
            out[b["sample_id"]] = {"is_environmental": None, "gri_standard": "", "gri_disclosure": "", "evidence": "",
                                   "needs_review": False,
                                   "note": "Model: qua lọc môi trường nhưng chưa gán (giới hạn số block chạy thử)"}
        else:
            out[b["sample_id"]] = {"is_environmental": False, "gri_standard": "", "gri_disclosure": "", "evidence": "",
                                   "needs_review": bool(b.get("_quality")),
                                   "note": f"Model: không qua lọc môi trường (p_env={b.get('_p_env', 0):.2f})"
                                           + (f"; {b['_quality']}" if b.get("_quality") else "")}
    return out


# ---------------------------------------------------------------- xuất Excel
YELLOW = PatternFill("solid", fgColor="FFF2CC")
RECOMMENDED_FILL = PatternFill("solid", fgColor="DDEBF7")


def write_blocks_copy(src, dst, block_label):
    """Bản sao file gốc (src: đường dẫn hoặc file đã mở): giữ nguyên sheet và thứ tự,
    chỉ điền 6 cột nhãn trong sheet Blocks; block cần duyệt được tô vàng."""
    wb = load_workbook(src)
    ws = wb["Blocks"]
    header = [c.value for c in ws[1]]
    col = {}
    for name in LABEL_COLS:
        if name in header:
            col[name] = header.index(name) + 1
        else:
            pos = ws.max_column + 1
            ws.cell(row=1, column=pos, value=name)
            header.append(name)
            col[name] = pos
    id_col = header.index("block_id") + 1
    for row in range(2, ws.max_row + 1):
        lab = block_label.get(ws.cell(row=row, column=id_col).value)
        for name in LABEL_COLS:
            ws.cell(row=row, column=col[name], value=None if lab is None else lab[name])
        if lab and lab.get("review_tier") == "REQUIRED":
            for name in LABEL_COLS:
                ws.cell(row=row, column=col[name]).fill = YELLOW
        elif lab and lab.get("review_tier") == "RECOMMENDED":
            ws.cell(row=row, column=col["note"]).fill = RECOMMENDED_FILL
    wb.save(dst)


def write_details(dst, label_df, src_name, label, n_blocks, n_kept):
    """Chi tiết từng block đã gán (sheet Labels) + đếm theo mã (Summary) + thông tin lần chạy (Info)."""
    summary = []
    if len(label_df):
        exploded = label_df.assign(code=label_df["gri_codes"].str.split("; ")).explode("code")
        for code, g in exploded[exploded["code"].fillna("") != ""].groupby("code"):
            summary.append({"mức": "DISCLOSURE" if "-" in code else "STANDARD", "nhãn": code, "số block": len(g),
                            "trang": ", ".join(map(str, sorted(set(g["page"]))[:10])),
                            "ví dụ": g["text"].iloc[0][:200]})
        for lvl in ("ENV", "NONE"):
            g = label_df[label_df["label_level"] == lvl]
            summary.append({"mức": lvl, "nhãn": "-", "số block": len(g), "trang": "", "ví dụ": ""})
    info = pd.DataFrame([{"Mục": k, "Giá trị": v} for k, v in [
        ("File đầu vào", src_name), ("Model", label), ("Số block nội dung", n_blocks),
        ("Số block gửi gán nhãn (qua lọc môi trường)", n_kept),
        ("Bắt buộc review", int(label_df.get("review_required", pd.Series(dtype=bool)).sum())
         if len(label_df) else 0),
        ("Khuyến nghị review", int(label_df.get("review_recommended", pd.Series(dtype=bool)).sum())
         if len(label_df) else 0),
        ("Tổng dòng cần người xem (giữ needs_review tương thích)",
         int(label_df["needs_review"].sum()) if len(label_df) else 0)]])
    with pd.ExcelWriter(dst, engine="openpyxl") as w:
        label_df.to_excel(w, sheet_name="Labels", index=False)
        pd.DataFrame(summary).to_excel(w, sheet_name="Summary", index=False)
        info.to_excel(w, sheet_name="Info", index=False)
    wb = load_workbook(dst)
    ws = wb["Labels"]
    if len(label_df):
        rcol = list(label_df.columns).index("needs_review")
        for row in ws.iter_rows(min_row=2):
            if row[rcol].value:
                for c in row:
                    c.fill = YELLOW
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    for letter, width in {"H": 80, "N": 50, "Q": 50, "T": 40}.items():
        ws.column_dimensions[letter].width = width
    wb.save(dst)


def save_excel(src, name, blocks, label_df, label, n_kept, out_dir=None):
    """Lưu 2 file kết quả (không sửa file gốc). Trả về (file Blocks đã gán nhãn, file chi tiết)."""
    out_dir = Path(out_dir or OUT / "labeled")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(name).name.replace(".output.xlsx", "").replace(".xlsx", "")
    f_blocks, f_details = out_dir / f"{stem}.gri_labeled.xlsx", out_dir / f"{stem}.gri_details.xlsx"
    write_blocks_copy(src, f_blocks, block_labels(blocks, label_df, label))
    write_details(f_details, label_df, name, label, len(blocks), n_kept)
    return f_blocks, f_details


# ---------------------------------------------------------------- dòng lệnh
def main():
    ap = argparse.ArgumentParser(description="Gán nhãn GRI 301-308 cho một file Excel (sheet Blocks)")
    ap.add_argument("excel")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"model Ollama (mặc định {DEFAULT_MODEL})")
    ap.add_argument("--no-llm", action="store_true", help="chỉ dùng baseline, không gọi LLM")
    ap.add_argument("--env-threshold", type=float, default=ENV_DECISION_THRESHOLD,
                    help="ngưỡng p_env để block được gửi LLM gán nhãn")
    ap.add_argument("--max-blocks", type=int, default=None, help="chỉ xử lý n block môi trường đầu (chạy thử)")
    ap.add_argument("--out-dir", default=str(OUT / "labeled"), help="thư mục lưu Excel kết quả")
    a = ap.parse_args()
    t0 = time.time()

    src = Path(a.excel)
    if not src.exists():
        raise SystemExit(f"✗ Không thấy file {src}")
    if not a.no_llm:
        err = check_ollama(a.model)
        if err:
            raise SystemExit(f"✗ {err}\n  (Muốn chạy không cần LLM: thêm --no-llm)")
    blocks = read_blocks(src, src.name)
    try:
        know = prepare_knowledge({b["document_id"] for b in blocks})
    except FileNotFoundError as e:
        raise SystemExit(f"✗ {e}")
    print(f"Đọc {src.name}: {len(blocks)} block nội dung | kiến thức: {know['pool_size']} block đã gán, "
          f"{len(know['cards'])} thẻ")
    env_blocks = filter_blocks(blocks, know, a.env_threshold)
    kept = env_blocks[:a.max_blocks or None]
    by_block = prepare_blocks(kept, know)
    print(f"Lọc môi trường: {len(env_blocks)}/{len(blocks)} block"
          + (f" (chạy thử {len(kept)} block đầu)" if len(kept) < len(env_blocks) else ""))

    rows = []
    cache = OUT / "llm_raw_blocks" / src.stem
    for i, b in enumerate(kept, 1):
        res = label_block(b, by_block.get(b["sample_id"]), know, a.model, not a.no_llm, cache)
        if res:
            rows.append(res)
        if i % 5 == 0 or i == len(kept):
            print(f"  ... {i}/{len(kept)} block ({time.time() - t0:.0f}s)", flush=True)
    label_df = pd.DataFrame(rows)

    # In kết quả ra màn hình: mỗi block môi trường có nhãn
    for r in (label_df.to_dict("records") if len(label_df) else []):
        if r["label_level"] == "NONE":
            continue
        flag = ("  ⚠ BẮT BUỘC: " if r.get("review_tier") == "REQUIRED" else
                "  ◷ KHUYẾN NGHỊ: " if r.get("review_tier") == "RECOMMENDED" else "")
        flag += r["review_reason"] if flag else ""
        print(f"\n■ {r['block_id']} (trang {r['page']}) [{r['gri_codes'] or 'ENV'}] ({r['confidence']:.2f}){flag}")
        print(f"  {r['text'][:200]}")
    lv = Counter(label_df["label_level"]) if len(label_df) else {}
    mandatory = int(label_df["needs_review"].sum()) if len(label_df) else 0
    recommended = int(label_df.get("review_recommended", pd.Series(dtype=bool)).sum()) if len(label_df) else 0
    print(f"\nXong ({time.time() - t0:.0f}s). {len(label_df)} block: {dict(lv)} | "
          f"bắt buộc review: {mandatory} | khuyến nghị review: {recommended}")

    label = "baseline" if a.no_llm else f"{a.model} (legacy prompt)"
    f_blocks, f_details = save_excel(src, src.name, blocks, label_df, label, len(kept), a.out_dir)
    print(f"Đã lưu Excel: {f_blocks}\n              {f_details}")


if __name__ == "__main__":
    main()

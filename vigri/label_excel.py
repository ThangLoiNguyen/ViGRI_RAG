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

from vigri.common import (F_BASELINE_REPORT, F_CALIBRATION, F_SAMPLES, F_STANDARDS, F_TRAIN, OUT, clean_reason,
                          is_substring, norm_text, parse_disclosures, read_jsonl, reason_says_general, to_standard,
                          assert_no_external_holdout_records)
from vigri.d2_dataset import blocks_to_records
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, fit_calibration, predict_baseline
from vigri.d4_retrieve import retrieve
from vigri.d5_classify import fuse_candidates, kb_from_cards, nearest
from vigri.llm import DEFAULT_MODEL, cached_call, check_ollama, extract_json
from vigri.rules import (business_only_non_environmental, disclosure_requirements_met,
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


ENV_DECISION_THRESHOLD = _saved_threshold("environmental", 0.5)
DISCLOSURE_THRESHOLD = _saved_threshold("disclosure_global", 0.70)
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
  "gri_codes": ["GRI 30x-y", "GRI 30x", ...]  (DISCLOSURE/STANDARD: một hoặc nhiều mã; ENV, NONE: []),
  "evidence": {"GRI 30x-y": ["<trích dẫn nguyên văn từ target>"], "ENV": ["<trích dẫn>"]},
  "candidate_assessments": [{"code": "GRI 30x-y", "supported": true | false,
    "evidence": ["<trích dẫn nguyên văn nếu supported=true>"], "reason": "<lý do ngắn>"}],
  "decision": "YES" | "UNCERTAIN", "confidence": <0..1>, "reason": "<lý do ngắn bằng TIẾNG VIỆT>"
}"""


def block_output_schema(block_id, candidates):
    """JSON Schema thật dùng cho constrained decoding của Ollama.

    Schema được tạo theo candidate của từng block. Hậu kiểm deterministic vẫn là
    lớp bảo vệ cuối vì schema chỉ đảm bảo cấu trúc, không đảm bảo nội dung đúng.
    """
    candidates = list(dict.fromkeys(candidates))
    standards = [f"GRI 30{i}" for i in range(1, 9)]
    allowed_codes = candidates + standards
    assessment = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "enum": candidates or ["NO_CANDIDATE"]},
            "supported": {"type": "boolean"},
            "evidence": {"type": "array", "maxItems": 1,
                         "items": {"type": "string", "maxLength": 320}},
            "reason": {"type": "string", "maxLength": 180},
        },
        "required": ["code", "supported", "evidence", "reason"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "block_id": {"type": "string", "const": str(block_id)},
            "level": {"type": "string", "enum": ["DISCLOSURE", "STANDARD", "ENV", "NONE"]},
            "gri_codes": {"type": "array", "items": {"type": "string", "enum": allowed_codes}},
            "evidence": {
                "type": "object",
                "propertyNames": {"enum": allowed_codes + ["ENV"]},
                "additionalProperties": {"type": "array", "maxItems": 2,
                                         "items": {"type": "string", "maxLength": 500}},
            },
            "candidate_assessments": {
                "type": "array", "items": assessment,
                "minItems": len(candidates), "maxItems": len(candidates),
            },
            "decision": {"type": "string", "enum": ["YES", "UNCERTAIN"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string", "maxLength": 240},
        },
        "required": ["block_id", "level", "gri_codes", "evidence", "candidate_assessments",
                     "decision", "confidence", "reason"],
        "additionalProperties": False,
    }

BLOCK_RULES = """NGÔN NGỮ: trường "reason" PHẢI viết bằng TIẾNG VIỆT, ngắn gọn, ghi theo đường đi của cây quyết định
(vd "B2 có số liệu -> B3 nhánh 305 -> B4 khớp 305-5"). Không dùng tiếng Trung, không dùng tiếng Anh.

GÁN NHÃN CHO CẢ ĐOẠN THEO CÂY QUYẾT ĐỊNH (quy ước của nhóm, đã thống nhất với giảng viên):
B0. Đoạn chỉ nói về CHI PHÍ, GIÁ CẢ, THỊ TRƯỜNG, lợi nhuận, kinh doanh (kể cả có nhắc năng lượng, nguyên liệu) -> NONE.
B1. Đoạn có nói về môi trường không?  Không -> NONE.
B2. Có -> Đoạn có nêu KẾT QUẢ / SỐ LIỆU / BIỆN PHÁP ĐÃ THỰC HIỆN không?
      Không (cam kết, mục tiêu, định hướng, kế hoạch, khẳng định chung "luôn tuân thủ/bảo vệ môi trường") -> ENV.
B3. Có -> Thuộc nhánh nào?
      301 nguyên vật liệu (kể cả nguyên liệu chính của ngành có nêu khối lượng) | 302 năng lượng (điện, nhiên liệu)
      303 nước, nước thải | 304 đa dạng sinh học | 305 phát thải (khí nhà kính, CO2, khí thải)
      306 chất thải rắn/nguy hại/phế liệu | 307 tuân thủ, vi phạm pháp luật môi trường | 308 nhà cung cấp
B4. Có khớp đúng yêu cầu của một mã trong nhánh không?
      Có -> mã "GRI 30x-y".   Không -> chỉ nhánh "GRI 30x".
Một đoạn có thể công bố NHIỀU nội dung: liệt kê ĐỦ các mã/nhánh mà đoạn thực sự công bố trong "gri_codes".
Đánh giá ĐỘC LẬP TỪNG mã disclosure được phép trong "candidate_assessments"; phải có đúng một assessment
cho mỗi candidate. `supported=true` chỉ khi chính target đủ yêu cầu mã và có evidence nguyên văn.
Với mỗi mã, evidence phải là một hoặc nhiều trích dẫn NGUYÊN VĂN, liên tục và thực sự nằm trong đoạn target.
TUYỆT ĐỐI không dùng câu chữ từ NGỮ CẢNH, VÍ DỤ, CANDIDATE hoặc Evidence ví dụ làm evidence cho target.
Nếu target quá ngắn hoặc không chứa bằng chứng cho mã thì không được suy diễn từ ví dụ; trả ENV hoặc NONE.
Không chép cả đoạn nếu chỉ một câu là bằng chứng. ENV dùng khóa "ENV"; NONE dùng evidence rỗng.
level = mức cao nhất: DISCLOSURE nếu có ít nhất một mã "GRI 30x-y"; STANDARD nếu chỉ có nhánh "GRI 30x";
ENV (môi trường chung, gri_codes = []) | NONE (gri_codes = []).

Phân biệt dễ nhầm:
- Nói về phát thải thì là 305, không gán 302. 302-1 = số liệu tiêu thụ năng lượng; 302-4 = biện pháp/kết quả giảm, tiết kiệm năng lượng.
- Đoạn nói chung về tiêu chuẩn chất lượng, an toàn, ISO mà không có nội dung môi trường cụ thể -> ENV hoặc NONE.
Ví dụ (minh họa, không thuộc tài liệu đang gán):
- "Công ty cam kết đạt phát thải ròng bằng 0 vào năm 2050." -> ENV (B2: chỉ là cam kết)
- "Nhà máy A được chứng nhận trung hòa carbon năm 2024 nhờ chuyển sang điện mặt trời." -> DISCLOSURE, ["GRI 305-5"]
- "Tổng lượng điện tiêu thụ năm 2024 đạt 18,2 triệu kWh. Nước thải được xử lý đạt QCVN 11:2015/BTNMT trước khi xả ra
  môi trường." -> DISCLOSURE, ["GRI 302-1", "GRI 303-2"]
- "Công ty ưu tiên sử dụng gỗ rừng trồng có nguồn gốc rõ ràng." -> STANDARD, ["GRI 301"]
- "Trong năm, các nhà máy sử dụng 250.000 tấn sữa tươi nguyên liệu và 12.000 tấn đường." -> DISCLOSURE, ["GRI 301-1"]
- "Doanh thu thuần năm 2024 tăng 12%." -> NONE
- "Giá nguyên liệu đầu vào và chi phí năng lượng tăng, gây áp lực lên biên lợi nhuận." -> NONE (B0)
Không chắc chắn thì decision = "UNCERTAIN" và confidence thấp (dưới 0.6); chỉ dùng confidence >= 0.9 khi đoạn rất rõ ràng."""


def build_block_prompt(block, candidates, kb, prev_text="", next_text=""):
    section = " > ".join(x for x in [block.get("chapter"), block.get("section_title"), block.get("subsection_title")] if x)
    lines = ["TASK:", "Gán nhãn GRI môi trường (GRI 301-308) cho CẢ ĐOẠN VĂN trích từ báo cáo thường niên.",
             "", BLOCK_RULES, "",
             "NGỮ CẢNH:", f"Document: {block['document_id']} | Page: {block['page']} | Section: {section or '-'}",
             f"Đoạn trước (chỉ context, không làm evidence): {(prev_text or '(không có)')[:400]}",
             f"Đoạn sau (chỉ context, không làm evidence): {(next_text or '(không có)')[:400]}", "",
             "ĐOẠN VĂN CẦN GÁN NHÃN:", block["target_text"][:MAX_BLOCK_CHARS], ""]
    general = nearest(block["target_text"], kb["general"], 3)
    if general:
        lines.append("VÍ DỤ MỨC ENV (môi trường chung, KHÔNG gán mã):")
        lines += [f"- {g['text'][:250]}" for g in general]
        lines.append("")
    for i, c in enumerate(candidates, 1):
        card = kb["cards"][c]
        lines += [f"CANDIDATE {i}: {card['gri_code']} - {card['title_vi']}",
                  f"  Định nghĩa: {card['description']}",
                  f"  Nên gán khi: {', '.join(card['inclusion_cues'][:10])}",
                  f"  Không gán khi: {'; '.join(card['exclusion_notes'][:3]) or '-'}"]
        for ex in nearest(block["target_text"], kb["examples"].get(c, []), 1):
            lines.append(f"  Ví dụ đã gán: {ex['text'][:250]}")
            if ex.get("evidence"):
                lines.append(f"  Evidence ví dụ: {' | '.join(ex['evidence'])[:300]}")
        for neg in nearest(block["target_text"], kb.get("hardneg", {}).get(c, []), 1):
            lines.append(f"  Phản ví dụ KHÔNG gán {c}: {neg['text'][:220]}")
    lines += ["", "NHẮC LẠI: chỉ nội dung dưới mục ĐOẠN VĂN CẦN GÁN NHÃN được dùng làm bằng chứng; "
                   "không sao chép nội dung ví dụ hoặc candidate.",
              f"MÃ DISCLOSURE ĐƯỢC PHÉP: {', '.join(candidates) or '-'}. "
                  f"Nhánh (chỉ GRI 30x) được dùng GRI 301 đến GRI 308.",
              "", "OUTPUT:", "Trả về DUY NHẤT JSON đúng schema:",
              BLOCK_SCHEMA.replace("<block_id>", block["sample_id"])]
    return "\n".join(lines)


def block_candidates(cand_lists):
    """Gộp các danh sách candidate thành danh sách cho cả block: ưu tiên mã xuất hiện nhiều và điểm cao."""
    score = defaultdict(float)
    for cands in cand_lists:
        for rank, c in enumerate(cands):
            score[c["gri_code"]] += 1.0 / (rank + 1) + c.get("baseline_score", 0.0)
    return [c for c, _ in sorted(score.items(), key=lambda x: -x[1])][:MAX_BLOCK_CANDIDATES]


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
                issues.append(f"mã {code} ngoài taxonomy ViGRI 24 mã")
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


def validated_candidate_assessments(item, allowed, text, kb):
    """Chuẩn hóa assessment one-vs-rest; bỏ code/evidence ngoài target thay vì tin LLM."""
    out = {}
    raw = item.get("candidate_assessments") if isinstance(item, dict) else None
    if not isinstance(raw, list):
        return out
    for row in raw:
        if not isinstance(row, dict):
            continue
        found = parse_disclosures(str(row.get("code") or ""))
        if not found or found[0] not in allowed:
            continue
        code = found[0]
        supported = row.get("supported") is True or str(row.get("supported", "")).lower() == "true"
        spans = row.get("evidence") or []
        spans = [spans] if isinstance(spans, str) else spans if isinstance(spans, list) else []
        valid = [str(span).strip() for span in spans
                 if isinstance(span, str) and is_substring(span, text)
                 and evidence_supported(span, code, kb)]
        out[code] = {"supported": supported, "evidence": valid,
                     "reason": str(row.get("reason") or "").strip()}
    return out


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
    return blocks


KNOWLEDGE_VERSION = 7  # cross-fitted calibration + refit production classifier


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
    cal_fingerprint = None
    if calibration_records:
        fc = F_CALIBRATION.stat(); cal_fingerprint = [fc.st_size, fc.st_mtime_ns]
    report_fingerprint = None
    if F_BASELINE_REPORT.exists():
        fr = F_BASELINE_REPORT.stat(); report_fingerprint = [fr.st_size, fr.st_mtime_ns]
    key = json.dumps([KNOWLEDGE_VERSION, str(samples_path.resolve()), fs.st_size, fs.st_mtime_ns,
                      fk.st_size, fk.st_mtime_ns, cal_fingerprint, report_fingerprint, sorted(exclude)])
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
    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    active_codes = {s["gri_code"] for s in standards}
    outside = sorted({code for r in training_pool for code in r.get("labels", [])} - active_codes)
    if outside:
        raise ValueError(f"Corpus có nhãn ngoài taxonomy ViGRI runtime: {outside}")
    cards = build_cards(standards, training_pool)
    observed_counts = Counter(code for r in training_pool for code in r["labels"])
    zero_shot_codes = {s["gri_code"] for s in standards if observed_counts[s["gri_code"]] == 0}
    baseline = fit_baseline(pool)
    if calibration_pool:
        fit_calibration(baseline, calibration_pool)
        fitted_calibration = baseline["calibration"]
        baseline = fit_baseline(training_pool)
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
    know = {"pool_size": len(training_pool), "calibration_size": len(calibration_pool),
            "cards": cards, "kb": kb_from_cards(cards), "model": baseline,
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
        b["_env"] = bool(pe >= env_threshold or strong_kw or has_environmental_measurement(b["target_text"]))
        if b["_env"]:
            kept.append(b)
    return kept


def prepare_blocks(kept, know, fuse_baseline=3):
    """Candidate (retriever top 5 + tối đa fuse_baseline nhãn baseline) cho từng block môi trường;
    trả {block_id: bản ghi block}."""
    rows = [{**{x: b[x] for x in ["document_id", "page", "chapter", "section_title", "subsection_title",
                                  "content_type", "target_text"]},
             "sample_id": b["sample_id"], "block_id": b["sample_id"], "previous_text": b.get("_prev", ""),
             "next_text": b.get("_next", "")}
            for b in kept]
    if not rows:
        return {}
    retr = {r["sample_id"]: r["candidates"] for r in retrieve(rows, know["cards"], 5)}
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
    if issues:
        score = min(score, 0.59)
    return round(max(score, 0.01), 2), round(raw, 2)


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


def label_block(b, r, know, model=None, use_llm=True, cache_dir=None):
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
            "reason": b.get("_forced_reason") or "luật bảo vệ block ngắn",
            "candidates": "", "needs_review": False, "review_reason": "", "note": "",
        }
    it, cands = None, []
    structured_output_attempts, structured_output_failures = 0, []
    if use_llm:
        cands = block_candidates([r["_cands"]])
        cache_dir = Path(cache_dir or OUT / "llm_raw_blocks")
        prompt = build_block_prompt(b, cands, know["kb"], b.get("_prev", ""), b.get("_next", ""))
        output_schema = block_output_schema(b["sample_id"], cands)
        for tag in ("", "_retry"):                  # JSON hỏng/thiếu -> hỏi lại một lần
            name = b["sample_id"] + tag
            structured_output_attempts += 1
            try:
                text = cached_call(prompt, cache_dir / f"{name}.json", model,
                                   prompt_path=cache_dir / f"{name}.prompt.txt", json_mode=output_schema)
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
    assessments = validated_candidate_assessments(it or {}, set(cands), text, know["kb"])
    evidence_map, evidence_issues = extract_evidence(
        it or {}, text, codes, know["kb"], lvl, allow_topic_fallback=not source.startswith("llm"))
    if source.startswith("llm"):
        issues.extend(evidence_issues)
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
    # Evidence đúng chủ đề chưa có nghĩa là đủ yêu cầu disclosure.
    # Ví dụ: "221 tấn CO2" không xác định Scope 1/2; giá nguyên liệu
    # không phải khối lượng GRI 301-1.
    if codes and source.startswith("llm"):
        rejected = []
        for code in list(codes):
            if "-" not in code:
                continue
            ok, requirement_reason = disclosure_requirements_met(text, code)
            if not ok:
                rejected.append(code)
                evidence_map.pop(code, None)
                issues.append(f"đã loại {code}: {requirement_reason}")
        if rejected:
            codes = [code for code in codes if code not in rejected]
            if codes:
                lvl = "DISCLOSURE" if any("-" in code for code in codes) else "STANDARD"
            elif business_only_non_environmental(text):
                lvl, evidence_map = "NONE", {}
            elif target_environmental_signal(text):
                branches = list(dict.fromkeys(to_standard(code) for code in rejected
                                              if topic_supported(text, code)))
                if branches:
                    lvl, codes = "STANDARD", branches
                    evidence_map = {code: best_evidence(text, code, know["kb"], allow_topic=True)
                                    for code in codes}
                    evidence_map = {code: spans for code, spans in evidence_map.items() if spans}
                else:
                    lvl, codes, evidence_map = "ENV", [], {"ENV": [text]}
            else:
                lvl, codes, evidence_map = "NONE", [], {}
    elif lvl == "ENV" and not target_environmental_signal(text):
        lvl, evidence_map = "NONE", {}
        issues.append("đã hạ ENV về NONE vì tín hiệu môi trường chỉ đến từ context/model")
    # Candidate-wise one-vs-rest nằm trong cùng response LLM. Chỉ phục hồi khi assessment
    # khẳng định độc lập, evidence hợp lệ và deterministic disclosure gate cùng đồng ý.
    if source.startswith("llm") and assessments:
        for code in [c for c in cands if c in assessments and assessments[c]["supported"]]:
            if code in codes or sum("candidate-wise verifier" in issue for issue in issues) >= MAX_RECOVERED_DISCLOSURES:
                continue
            spans = assessments[code]["evidence"]
            requirements_ok, _ = disclosure_requirements_met(text, code)
            if not spans or not requirements_ok:
                continue
            codes = [c for c in codes if c != to_standard(code)] + [code]
            evidence_map.pop("ENV", None)
            evidence_map[code] = spans
            lvl = "DISCLOSURE"
            issues.append(f"đã bổ sung {code} qua candidate-wise verifier; cần duyệt")
        contradicted = [c for c in codes if c in assessments and not assessments[c]["supported"]]
        if contradicted:
            issues.append("LLM tự mâu thuẫn giữa nhãn cuối và candidate assessment: " + ", ".join(contradicted))
    top = max(r["_scores"].items(), key=lambda x: x[1]) if r["_scores"] else (None, 0.0)
    promote_threshold = (r.get("_label_thresholds") or {}).get(top[0], DISCLOSURE_THRESHOLD)
    if source.startswith("llm") and lvl in ("ENV", "STANDARD") and top[0] in set(cands) and \
            top[1] >= promote_threshold:
        promoted_evidence = best_evidence(text, top[0], know["kb"])
        requirements_ok, _ = disclosure_requirements_met(text, top[0])
        if promoted_evidence and requirements_ok:
            codes = [c for c in codes if to_standard(c) != to_standard(top[0])] + [top[0]]
            lvl = "DISCLOSURE"
            evidence_map.pop("ENV", None)
            evidence_map[top[0]] = promoted_evidence
            issues = [i for i in issues if i != "không có evidence hợp lệ trong target cho ENV"]
            issues.append(f"đã nâng {top[0]} từ baseline mạnh ({top[1]:.2f}) và cue nguyên văn; cần duyệt")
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
            if candidate_code in codes or candidate_code not in candidate_set or candidate_score < recovery_threshold:
                continue
            recovered_evidence = best_evidence(text, candidate_code, know["kb"])
            requirements_ok, _ = disclosure_requirements_met(text, candidate_code)
            if not recovered_evidence or not requirements_ok:
                continue
            codes.append(candidate_code)
            evidence_map[candidate_code] = recovered_evidence
            recovered += 1
            issues.append(f"đã bổ sung {candidate_code} bị LLM bỏ sót từ baseline rất mạnh "
                          f"({candidate_score:.2f}); cần duyệt")
    if dec == "UNCERTAIN":
        issues.append("model không chắc chắn")
    if conf < LOW_CONFIDENCE:
        issues.append(f"độ tin cậy thô thấp ({conf:.2f})")
    if source.startswith("llm") and top[1] >= 0.7 and r["_p_env"] >= 0.5 and \
            to_standard(top[0]) not in {to_standard(c) for c in codes}:
        issues.append(f"baseline nghiêng về {top[0]} ({top[1]:.2f})")
    if source.startswith("llm") and codes and is_commitment(text):
        issues.append(f"đã tự hạ {', '.join(codes)} về ENV: đoạn là cam kết/mục tiêu, chưa có kết quả")
        lvl, codes, evidence_map = "ENV", [], {"ENV": [text]}
    if business_only_non_environmental(text) or social_work_environment_only(text):
        if lvl != "NONE":
            issues.append("đã hạ về NONE theo B0: ngữ cảnh kinh doanh/xã hội/môi trường làm việc")
        lvl, codes, evidence_map = "NONE", [], {}
    if lvl in ("NONE", "ENV") and mentions_material_quantity(text):
        issues.append("có thể là GRI 301-1 (nguyên liệu có nêu khối lượng)")
    ctx = f"{r.get('section_title', '')} {r.get('subsection_title', '')}"
    if source.startswith("llm"):
        for c in codes:
            if topic_mismatch(text, c, ctx):
                issues.append(f"đoạn không có từ khóa của nhánh {to_standard(c)}")
    q = text_quality(text)
    if q:
        issues.append(q)
    env = lvl != "NONE"
    discl = [c for c in codes if "-" in c]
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
    priority = review_priority(calibrated_conf, bool(final_issues), bool(zero_shot_selected))
    return {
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
        "candidates": "; ".join(c["gri_code"] for c in r["_cands"]),
        "needs_review": bool(final_issues), "review_reason": "; ".join(final_issues), "note": "",
    }


def block_labels(blocks, label_df, label):
    """6 cột nhãn mức block (đúng định dạng nhóm) cho MỌI block của file, kể cả block không qua lọc môi trường."""
    out = {}
    for r in (label_df.to_dict("records") if len(label_df) else []):
        out[r["block_id"]] = {
            "is_environmental": bool(r["is_environmental"]), "gri_standard": r["gri_standard"],
            "gri_disclosure": r["gri_disclosure"], "evidence": r["evidence"], "needs_review": bool(r["needs_review"]),
            "note": f"Model gán tự động ({label}) - cần người duyệt"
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
        if lab and lab["needs_review"]:
            for name in LABEL_COLS:
                ws.cell(row=row, column=col[name]).fill = YELLOW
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
        ("Số block cần duyệt", int(label_df["needs_review"].sum()) if len(label_df) else 0)]])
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
        flag = "  ⚠ " + r["review_reason"] if r["needs_review"] else ""
        print(f"\n■ {r['block_id']} (trang {r['page']}) [{r['gri_codes'] or 'ENV'}] ({r['confidence']:.2f}){flag}")
        print(f"  {r['text'][:200]}")
    lv = Counter(label_df["label_level"]) if len(label_df) else {}
    print(f"\nXong ({time.time() - t0:.0f}s). {len(label_df)} block: {dict(lv)} | "
          f"cần duyệt: {int(label_df['needs_review'].sum()) if len(label_df) else 0}")

    label = "baseline" if a.no_llm else a.model
    f_blocks, f_details = save_excel(src, src.name, blocks, label_df, label, len(kept), a.out_dir)
    print(f"Đã lưu Excel: {f_blocks}\n              {f_details}")


if __name__ == "__main__":
    main()

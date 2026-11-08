"""Gán nhãn GRI hàng loạt cho MỘT file Excel chưa gán nhãn (đầu ra D1 của cô, sheet "Blocks"), theo CÂU.

Luồng (theo trao đổi với giảng viên):
  1. Lọc tầng A ở mức block: block nào thuộc nhánh E (môi trường)? -> baseline TF-IDF + LR (p_env)
     hoặc có từ khóa môi trường. Block không qua lọc -> FALSE, không chia câu (tiết kiệm thời gian).
  2. Chỉ trong các block môi trường: chia câu, mỗi câu được gán MỘT nhãn ở 1 trong 4 mức:
        DISCLOSURE  "GRI 30x-y"  câu công bố cụ thể nội dung của mã
        STANDARD    "GRI 30x"    câu thuộc rõ một nhánh nhưng không đủ cụ thể cho mã nào
        ENV         (không mã)   môi trường chung: cam kết, định hướng, khẳng định tuân thủ...
        NONE        (không mã)   câu không liên quan môi trường
     Candidate cho mỗi câu = retriever (thẻ GRI) + baseline (học từ nhãn của nhóm). LLM gán tất cả câu của
     một block trong MỘT lần gọi (có ngữ cảnh cả đoạn, đỡ tốn thời gian hơn gọi từng câu).
  3. Hậu kiểm + đánh dấu cần người duyệt (cột cuối): UNCERTAIN, độ tin cậy thấp, mã ngoài candidate,
     LLM và baseline lệch nhau mạnh, văn bản OCR lỗi/mất dấu, LLM không trả kết quả.

Kiến thức (KB + baseline) được dựng từ TOÀN BỘ dữ liệu đã gán nhãn (data/processed/samples.jsonl),
bỏ các bản ghi cùng document_id với file đầu vào. Cần chạy D2 trước:
    python run_pipeline.py --raw-dir data\\raw --test-dir data\\test --llm-scope none

Kết quả hiển thị trong app (tab "Gán nhãn cả file") hoặc in ra màn hình. Thêm --save-excel để xuất file
(không sửa file gốc):
  outputs/labeled/<tên>.gri_labeled.xlsx    bản sao file gốc, giữ nguyên sheet và thứ tự; sheet Blocks có
                                            6 cột nhãn sau table_json (mức block, tổng hợp từ các câu)
  outputs/labeled/<tên>.gri_sentences.xlsx  nhãn từng câu (sheet Sentences) + tổng hợp (sheet Summary)

Dùng:
  python -m vigri.label_excel data\\new\\VNM_2025_BCTN.output.xlsx --backend ollama --model qwen2.5:7b
  python -m vigri.label_excel file.xlsx --max-blocks 20          # chạy thử 20 block môi trường đầu
  python -m vigri.label_excel file.xlsx --no-llm                 # chỉ baseline (nhanh, kém chính xác hơn)
"""
import argparse
import json
import re
import shutil
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill

from vigri.common import (F_SAMPLES, F_STANDARDS, OUT, clean_reason, norm_text, parse_disclosures, read_jsonl,
                          reason_says_general, to_standard)
from vigri.d2_dataset import blocks_to_records
from vigri.rules import (STANDARD_TOPIC_WORDS, is_commitment, mentions_material_quantity,  # noqa: F401
                         topic_mismatch)
from vigri.d3_kb import build_cards
from vigri.d4_baseline import fit_baseline, predict_baseline
from vigri.d4_retrieve import TfidfBackend, retrieve
from vigri.d5_classify import fuse_candidates, kb_from_cards, nearest
from vigri.llm import ManualPending, cached_call, check_ollama, extract_json

LABEL_COLS = ["is_environmental", "gri_standard", "gri_disclosure", "evidence", "needs_review", "note"]
LEVELS = {"DISCLOSURE", "STANDARD", "ENV", "NONE"}
MAX_BLOCK_CANDIDATES = 7
LOW_CONFIDENCE = 0.6
VI_CHARS = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
ENV_KEYWORDS = ["môi trường", "phát thải", "khí nhà kính", "co2", "carbon", "net zero", "năng lượng", "điện năng",
                "kwh", "điện mặt trời", "nhiên liệu", "nước thải", "nguồn nước", "sử dụng nước", "chất thải",
                "rác thải", "tái chế", "nguyên vật liệu", "bao bì", "đa dạng sinh học", "trồng cây", "trồng rừng",
                "khí thải", "iso 14001", "xanh", "bền vững"]


# ---------------------------------------------------------------- tách câu
_ABBR = r"(?:TP|Tp|Q|P|TS|ThS|PGS|GS|Th\.S|St|Co|Ltd|v\.v|vs|No|Mr|Mrs|Dr)"


def split_sentences(text, min_len=20):
    """Tách đoạn tiếng Việt thành câu: ngắt ở . ! ? (theo sau là khoảng trắng + chữ hoa/số/ngoặc) và ở các
    dòng gạch đầu dòng; không ngắt sau chữ viết tắt hay số thập phân. Câu quá ngắn được gộp vào câu trước."""
    text = unicodedata.normalize("NFC", str(text or "")).strip()
    if not text:
        return []
    lines = [l.strip() for l in re.split(r"\n+|\s(?=[•●▪◦]\s)", text) if l.strip()]
    sents = []
    for line in lines:
        line = re.sub(r"^[•●▪◦\-–]\s*", "", line)
        protected = re.sub(rf"\b({_ABBR})\.", lambda m: m.group(1) + "<DOT>", line)
        parts = re.split(r"(?<=[.!?…])\s+(?=[\"“(\[A-ZĐÀ-Ỹ0-9])", protected)
        sents += [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    merged = []
    for s in sents:
        if merged and len(s) < min_len:
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    if len(merged) > 1 and len(merged[0]) < min_len:
        merged[1] = f"{merged[0]} {merged[1]}"
        merged = merged[1:]
    return merged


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


# ---------------------------------------------------------------- prompt mức câu
SENT_SCHEMA = """{
  "block_id": "<block_id>",
  "sentences": [
    {"id": "S1", "level": "DISCLOSURE" | "STANDARD" | "ENV" | "NONE",
     "gri_code": "GRI 30x-y" (DISCLOSURE) | "GRI 30x" (STANDARD) | null (ENV, NONE),
     "decision": "YES" | "UNCERTAIN", "confidence": <0..1>, "reason": "<lý do ngắn bằng TIẾNG VIỆT>"}
  ]
}"""

SENT_RULES = """NGÔN NGỮ: trường "reason" PHẢI viết bằng TIẾNG VIỆT, ngắn gọn, ghi theo đường đi của cây quyết định
(vd "B2 có số liệu -> B3 nhánh 305 -> B4 khớp 305-5"). Không dùng tiếng Trung, không dùng tiếng Anh.

GÁN MỖI CÂU ĐÚNG MỘT NHÃN THEO CÂY QUYẾT ĐỊNH (quy ước của nhóm, đã thống nhất với giảng viên):
B0. Câu nói về CHI PHÍ, GIÁ CẢ, THỊ TRƯỜNG, lợi nhuận, kinh doanh (kể cả có nhắc năng lượng, nguyên liệu) -> NONE.
B1. Câu có nói về môi trường không?  Không -> NONE.
B2. Có -> Câu có nêu KẾT QUẢ / SỐ LIỆU / BIỆN PHÁP ĐÃ THỰC HIỆN không?
      Không (cam kết, mục tiêu, định hướng, kế hoạch, khẳng định chung "luôn tuân thủ/bảo vệ môi trường") -> ENV.
B3. Có -> Thuộc nhánh nào?
      301 nguyên vật liệu (kể cả nguyên liệu chính của ngành có nêu khối lượng) | 302 năng lượng (điện, nhiên liệu)
      303 nước, nước thải | 304 đa dạng sinh học | 305 phát thải (khí nhà kính, CO2, khí thải)
      306 chất thải rắn/nguy hại/phế liệu | 307 tuân thủ, vi phạm pháp luật môi trường | 308 nhà cung cấp
B4. Có khớp đúng yêu cầu của một mã trong nhánh không?
      Có -> DISCLOSURE, gri_code = "GRI 30x-y".   Không -> STANDARD, gri_code = "GRI 30x" (chỉ nhánh).
Các mức: DISCLOSURE (mã cụ thể) | STANDARD (chỉ nhánh) | ENV (môi trường chung, gri_code = null) | NONE (gri_code = null).

Phân biệt dễ nhầm:
- Nói về phát thải thì là 305, không gán 302. 302-1 = số liệu tiêu thụ năng lượng; 302-4 = biện pháp/kết quả giảm, tiết kiệm năng lượng.
- Câu nói chung về tiêu chuẩn chất lượng, an toàn, ISO mà không có nội dung môi trường cụ thể -> ENV hoặc NONE.
- Dùng ngữ cảnh cả đoạn để hiểu câu, nhưng nhãn dựa vào nội dung của chính câu đó.
Ví dụ (minh họa, không thuộc tài liệu đang gán):
- "Công ty cam kết đạt phát thải ròng bằng 0 vào năm 2050." -> ENV (B2: chỉ là cam kết)
- "Nhà máy A được chứng nhận trung hòa carbon năm 2024 nhờ chuyển sang điện mặt trời." -> DISCLOSURE, GRI 305-5
- "Tổng lượng điện tiêu thụ năm 2024 đạt 18,2 triệu kWh." -> DISCLOSURE, GRI 302-1
- "Công ty ưu tiên sử dụng gỗ rừng trồng có nguồn gốc rõ ràng." -> STANDARD, GRI 301
- "Trong năm, các nhà máy sử dụng 250.000 tấn sữa tươi nguyên liệu và 12.000 tấn đường." -> DISCLOSURE, GRI 301-1
- "Nước thải được xử lý đạt QCVN 11:2015/BTNMT trước khi xả ra môi trường." -> DISCLOSURE, GRI 303-2
- "Doanh thu thuần năm 2024 tăng 12%." -> NONE
- "Giá nguyên liệu đầu vào và chi phí năng lượng tăng, gây áp lực lên biên lợi nhuận." -> NONE (B0)
Không chắc chắn thì decision = "UNCERTAIN" và confidence thấp (dưới 0.6); chỉ dùng confidence >= 0.9 khi câu rất rõ ràng."""


def build_block_prompt(block, sentences, candidates, kb, prev_text=""):
    section = " > ".join(x for x in [block.get("chapter"), block.get("section_title"), block.get("subsection_title")] if x)
    lines = ["TASK:", "Gán nhãn GRI môi trường (GRI 301-308) cho TỪNG CÂU trong đoạn văn trích từ báo cáo thường niên.",
             "", SENT_RULES, "",
             "NGỮ CẢNH:", f"Document: {block['document_id']} | Page: {block['page']} | Section: {section or '-'}",
             f"Đoạn trước: {(prev_text or '(không có)')[:400]}", "",
             "ĐOẠN VĂN CHỨA CÁC CÂU:", block["target_text"][:2500], "",
             "CÁC CÂU CẦN GÁN NHÃN:"]
    lines += [f"S{i}: {s}" for i, s in enumerate(sentences, 1)]
    lines.append("")
    general = nearest(block["target_text"], kb["general"], 3)
    if general:
        lines.append("VÍ DỤ MỨC ENV (môi trường chung, KHÔNG gán mã):")
        lines += [f"- {g['text'][:250]}" for g in general]
        lines.append("")
    if len(candidates) > 12:            # đưa đủ bộ mã: dạng rút gọn theo nhánh
        lines.append("BỘ MÃ GRI 301-308 (mã: tên - nội dung):")
        for c in candidates:
            card = kb["cards"][c]
            lines.append(f"- {c}: {card['title_vi']} - {card['description'][:180]}")
        candidates = []
    for i, c in enumerate(candidates, 1):
        card = kb["cards"][c]
        lines += [f"CANDIDATE {i}: {card['gri_code']} - {card['title_vi']}",
                  f"  Định nghĩa: {card['description']}",
                  f"  Nên gán khi: {', '.join(card['inclusion_cues'][:10])}",
                  f"  Không gán khi: {'; '.join(card['exclusion_notes'][:3]) or '-'}"]
        for ex in nearest(block["target_text"], kb["examples"].get(c, []), 1):
            lines.append(f"  Ví dụ đã gán: {ex['text'][:250]}")
    lines += ["", f"MÃ DISCLOSURE ĐƯỢC PHÉP: {', '.join(candidates) or 'mọi mã trong BỘ MÃ GRI ở trên'}. "
                  f"Mức STANDARD được dùng nhánh GRI 301 đến GRI 308.",
              "", "OUTPUT:", f"Trả về DUY NHẤT JSON, đủ {len(sentences)} câu (S1..S{len(sentences)}), đúng schema:",
              SENT_SCHEMA.replace("<block_id>", block["sample_id"])]
    return "\n".join(lines)


def block_candidates(sent_cands):
    """Gộp candidate của các câu thành danh sách cho cả block: ưu tiên mã xuất hiện ở nhiều câu và điểm cao."""
    score = defaultdict(float)
    for cands in sent_cands:
        for rank, c in enumerate(cands):
            score[c["gri_code"]] += 1.0 / (rank + 1) + c.get("baseline_score", 0.0)
    return [c for c, _ in sorted(score.items(), key=lambda x: -x[1])][:MAX_BLOCK_CANDIDATES]


def validate_sentence(item, allowed, valid_standards):
    """Chuẩn hóa nhãn một câu; trả về (level, code, decision, confidence, reason, issues)."""
    issues = []
    level = str(item.get("level") or "").upper()
    code = item.get("gri_code") or None
    if isinstance(code, str):
        found = parse_disclosures(code)
        std = re.findall(r"GRI\s*(30[1-8])", code)
        code = found[0] if found else (f"GRI {std[0]}" if std else None)
    if level not in LEVELS:
        level = "DISCLOSURE" if code and "-" in code else "STANDARD" if code else "ENV"
        issues.append("mức nhãn không hợp lệ")
    if level == "DISCLOSURE":
        if not code or "-" not in code:
            level, issues = ("STANDARD" if code else "ENV"), issues + ["DISCLOSURE thiếu mã"]
        elif code not in allowed:
            issues.append(f"mã {code} ngoài candidate")
            level, code = "STANDARD", to_standard(code)
    if level == "STANDARD":
        code = to_standard(code) if code else None
        if code not in valid_standards:
            level, code = "ENV", None
            issues.append("nhánh GRI không hợp lệ")
    if level in ("ENV", "NONE"):
        code = None
    decision = str(item.get("decision") or "YES").upper()
    try:
        conf = float(item.get("confidence", 0.7))
    except (TypeError, ValueError):
        conf = 0.5
    reason, hidden = clean_reason(item.get("reason"))
    if hidden:
        issues.append("lý do không phải tiếng Việt")
    if level in ("DISCLOSURE", "STANDARD") and reason_says_general(reason):
        issues.append("lý do nói câu là chung chung/cam kết nhưng nhãn lại là mã hoặc nhánh GRI")
    return level, code, decision, conf, reason, issues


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
    return blocks


def prepare_knowledge(exclude_doc_ids=()):
    """KB + baseline + retriever từ toàn bộ dữ liệu đã gán (bỏ các tài liệu trong exclude_doc_ids)."""
    if not F_SAMPLES.exists():
        raise FileNotFoundError("Chưa có data/processed/samples.jsonl. Chạy trước: "
                                "python run_pipeline.py --raw-dir data\\raw --test-dir data\\test --llm-scope none")
    pool = [r for r in read_jsonl(F_SAMPLES)
            if r["document_id"] not in set(exclude_doc_ids) and r.get("is_environmental") is not None]
    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    cards, _, _ = build_cards(standards, pool, [])
    return {"pool_size": len(pool), "cards": cards, "kb": kb_from_cards(cards), "model": fit_baseline(pool),
            "valid_standards": {s["standard"] for s in standards}}


SCREEN_PROMPT = """Dưới đây là các đoạn trích từ báo cáo thường niên tiếng Việt, mỗi đoạn có mã [Bn].
Liệt kê mã của MỌI đoạn có ÍT NHẤT MỘT câu liên quan đến MÔI TRƯỜNG: năng lượng, nước, nước thải, phát thải, khí nhà kính,
chất thải, nguyên vật liệu (kể cả khối lượng nguyên liệu sản xuất), đa dạng sinh học, tuân thủ pháp luật môi trường,
nhà cung cấp về môi trường, hoặc cam kết/định hướng/chính sách môi trường, phát triển bền vững, ESG.
Ưu tiên KHÔNG BỎ SÓT: phân vân thì vẫn liệt kê. Không liệt kê đoạn chỉ nói tài chính, nhân sự, quản trị, kinh doanh.

{items}

Trả về DUY NHẤT JSON: {{"env_ids": ["B1", "B7", ...]}}"""


def llm_screen(blocks, backend, model, cache_dir, batch=25, workers=1):
    """Sàng lọc block môi trường bằng LLM theo lô (tăng recall cho tầng A). Trả về tập sample_id."""
    batches = [blocks[i:i + batch] for i in range(0, len(blocks), batch)]

    def run(args):
        k, part = args
        items = "\n".join(f"[B{j}] {b['target_text'][:700]}" for j, b in enumerate(part, 1))
        try:
            text = cached_call(SCREEN_PROMPT.format(items=items), Path(cache_dir) / f"screen_{k:04d}.json",
                               backend, model, json_mode=True)
            out = extract_json(text)
            ids = out.get("env_ids", []) if isinstance(out, dict) else out
        except Exception as e:
            print(f"Sàng lọc lô {k}: lỗi {e}")
            return {b["sample_id"] for b in part}          # lỗi -> giữ cả lô, không bỏ sót
        keep = set()
        for x in ids:
            m = re.match(r"B?(\d+)", str(x).strip().upper())
            if m and 1 <= int(m.group(1)) <= len(part):
                keep.add(part[int(m.group(1)) - 1]["sample_id"])
        return keep

    found = set()
    with ThreadPoolExecutor(workers) as ex:
        for keep in ex.map(run, enumerate(batches)):
            found |= keep
    return found


def filter_blocks(blocks, know, env_threshold=0.3, extra_ids=()):
    """Tầng A: block môi trường = baseline p_env >= ngưỡng hoặc có từ khóa môi trường."""
    p_env, _ = predict_baseline(know["model"], blocks) if blocks else ([], None)
    kept = []
    for b, pe in zip(blocks, p_env):
        kw = [k for k in ENV_KEYWORDS if k in norm_text(b["target_text"])]
        b["_p_env"], b["_keywords"], b["_quality"] = float(pe), kw, text_quality(b["target_text"])
        b["_screened"] = b["sample_id"] in extra_ids
        if pe >= env_threshold or any(k not in ("xanh", "bền vững") for k in kw) or b["_screened"]:
            kept.append(b)
    return kept


def split_blocks(kept, know, query_type="Q1", fuse_baseline=3):
    """Chia câu trong các block môi trường + candidate (retriever + baseline) cho từng câu."""
    rows = []
    for b in kept:
        sents = [b["target_text"]] if b["content_type"] == "table" else split_sentences(b["target_text"])
        for k, s in enumerate(sents, 1):
            rows.append({**{x: b[x] for x in ["document_id", "page", "chapter", "section_title",
                                              "subsection_title", "content_type"]},
                         "sample_id": f"{b['sample_id']}_s{k:02d}", "block_id": b["sample_id"],
                         "target_text": s, "previous_text": "", "next_text": ""})
    if not rows:
        return {}
    retr = {r["sample_id"]: r["candidates"] for r in retrieve(rows, know["cards"], query_type, 5, TfidfBackend())}
    s_env, s_P = predict_baseline(know["model"], rows)
    for r, pe, prob in zip(rows, s_env, s_P):
        r["_p_env"] = float(pe)
        r["_scores"] = {c: float(v) for c, v in zip(know["model"]["classes"], prob)}
        r["_cands"] = fuse_candidates(retr[r["sample_id"]], r["_scores"], fuse_baseline)
    by_block = defaultdict(list)
    for r in rows:
        by_block[r["block_id"]].append(r)
    return by_block


def baseline_label(r):
    top = max(r["_scores"].items(), key=lambda x: x[1]) if r["_scores"] else (None, 0.0)
    if r["_p_env"] < 0.5:
        return "NONE", None, "YES", 1 - r["_p_env"], "baseline", []
    if top[1] >= 0.5:
        return "DISCLOSURE", top[0], "YES", top[1], "baseline", []
    if top[1] >= 0.3:
        return "STANDARD", to_standard(top[0]), "UNCERTAIN", top[1], "baseline", []
    return "ENV", None, "UNCERTAIN", r["_p_env"], "baseline", []


def label_block(b, rows, know, backend="ollama", model=None, use_llm=True, cache_dir=None, all_codes=False):
    """Gán nhãn mọi câu của một block. Trả về list dict nhãn câu (đã hậu kiểm, có cờ cần duyệt)."""
    if not rows:
        return []
    raw, cands = {}, []
    if use_llm:
        cands = sorted(know["kb"]["cards"]) if all_codes else block_candidates([r["_cands"] for r in rows])
        prompt = build_block_prompt(b, [r["target_text"] for r in rows], cands, know["kb"], b.get("_prev", ""))
        cache_dir = Path(cache_dir or OUT / "llm_raw_sentences")
        try:
            text = cached_call(prompt, cache_dir / f"{b['sample_id']}.json", backend, model,
                               prompt_path=cache_dir / f"{b['sample_id']}.prompt.txt", json_mode=True)
            out = extract_json(text)
            items = out.get("sentences", []) if isinstance(out, dict) else out
            raw = {str(it.get("id", "")).upper(): it for it in items if isinstance(it, dict)}
        except ManualPending:
            raise
        except Exception as e:
            print(f"{b['sample_id']}: lỗi {e}")
    who = f"llm:{model or backend}" if use_llm else "baseline"
    results = []
    for i, r in enumerate(rows, 1):
        it = raw.get(f"S{i}")
        if not use_llm:
            lvl, code, dec, conf, why, issues = baseline_label(r)
            source = "baseline"
        elif it is None:
            lvl, code, dec, conf, _, issues = baseline_label(r)
            why, dec, issues, source = "LLM không trả kết quả -> dùng baseline", "UNCERTAIN", \
                ["LLM không trả kết quả câu này"], "baseline"
        else:
            lvl, code, dec, conf, why, issues = validate_sentence(it, set(cands), know["valid_standards"])
            source = who
        issues = list(issues)
        if dec == "UNCERTAIN":
            issues.append("model không chắc chắn")
        if conf < LOW_CONFIDENCE:
            issues.append(f"độ tin cậy thấp ({conf:.2f})")
        top = max(r["_scores"].items(), key=lambda x: x[1]) if r["_scores"] else (None, 0.0)
        if source.startswith("llm") and top[1] >= 0.7 and r["_p_env"] >= 0.5 and \
                (code is None or to_standard(code) != to_standard(top[0])):
            issues.append(f"baseline nghiêng về {top[0]} ({top[1]:.2f})")
        if source.startswith("llm") and lvl in ("DISCLOSURE", "STANDARD") and is_commitment(r["target_text"]):
            issues.append(f"đã tự hạ {code} về ENV: câu là cam kết/mục tiêu, chưa có kết quả")
            lvl, code = "ENV", None
        if lvl in ("NONE", "ENV") and mentions_material_quantity(r["target_text"]):
            issues.append("có thể là GRI 301-1 (nguyên liệu có nêu khối lượng)")
        if source.startswith("llm") and lvl in ("DISCLOSURE", "STANDARD") and topic_mismatch(r["target_text"], code):
            issues.append(f"câu không có từ khóa của nhánh {to_standard(code)}")
        q = text_quality(r["target_text"])
        if q:
            issues.append(q)
        env = lvl != "NONE"
        results.append({
            "document_id": r["document_id"], "block_id": r["block_id"], "sentence_id": r["sample_id"],
            "page": r["page"], "chapter": r["chapter"], "section": r["section_title"],
            "subsection": r["subsection_title"], "content_type": r["content_type"], "text": r["target_text"],
            "is_environmental": env, "label_level": lvl,
            "gri_standard": to_standard(code) if code else "", "gri_disclosure": code if code and "-" in code else "",
            "evidence": f"{code}: «{r['target_text']}»" if code else (f"ENV: «{r['target_text']}»" if env else ""),
            "confidence": round(conf, 2), "source": source, "reason": why,
            "candidates": "; ".join(c["gri_code"] for c in r["_cands"]),
            "needs_review": bool(issues), "review_reason": "; ".join(dict.fromkeys(issues)), "note": "",
        })
    return results


def block_labels(blocks, sent_df, by_block, label):
    """Tổng hợp nhãn câu lên mức block (đúng định dạng 6 cột nhãn của nhóm)."""
    out = {}
    for bid, g in (sent_df.groupby("block_id") if len(sent_df) else []):
        discl = [c for c, _ in Counter(x for x in g["gri_disclosure"] if x).most_common()]
        stds = list(dict.fromkeys(list(map(to_standard, discl)) + [x for x in g["gri_standard"] if x]))
        ev = [e for e in g["evidence"] if e and not e.startswith("ENV")] or [e for e in g["evidence"] if e][:1]
        reasons = "; ".join(dict.fromkeys(x for x in g["review_reason"] if x))
        out[bid] = {"is_environmental": bool(g["is_environmental"].any()), "gri_standard": "; ".join(stds),
                    "gri_disclosure": "; ".join(discl), "evidence": "\n".join(ev),
                    "needs_review": bool(g["needs_review"].any()),
                    "note": f"Model gán tự động ({label}) theo câu - cần người duyệt" + (f"; {reasons}" if reasons else "")}
    for b in blocks:
        if b["sample_id"] not in out and b["sample_id"] not in by_block:
            out[b["sample_id"]] = {"is_environmental": False, "gri_standard": "", "gri_disclosure": "", "evidence": "",
                                   "needs_review": bool(b.get("_quality")),
                                   "note": f"Model: không qua lọc tầng A (p_env={b.get('_p_env', 0):.2f})"
                                           + (f"; {b['_quality']}" if b.get("_quality") else "")}
    return out


# ---------------------------------------------------------------- dòng lệnh
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("excel")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai", "anthropic", "claude-cli", "manual"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-llm", action="store_true", help="chỉ dùng baseline, không gọi LLM")
    ap.add_argument("--env-threshold", type=float, default=0.3, help="ngưỡng p_env để block vào bước chia câu")
    ap.add_argument("--max-blocks", type=int, default=None, help="chỉ xử lý n block môi trường đầu (chạy thử)")
    ap.add_argument("--query-type", default="Q1", choices=["Q1", "Q2", "Q3"])
    ap.add_argument("--fuse-baseline", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--save-excel", action="store_true", help="xuất thêm file Excel kết quả")
    ap.add_argument("--out-dir", default=str(OUT / "labeled"), help="thư mục lưu Excel khi --save-excel")
    ap.add_argument("--llm-screen", action="store_true", help="sàng lọc block môi trường thêm bằng LLM (tăng recall)")
    ap.add_argument("--all-codes", action="store_true", help="đưa đủ 32 mã GRI cho LLM thay vì candidate retriever")
    a = ap.parse_args()
    t0 = time.time()

    src = Path(a.excel)
    if not src.exists():
        raise SystemExit(f"✗ Không thấy file {src}")
    if not a.no_llm and a.backend == "ollama":
        err = check_ollama(a.model)
        if err:
            raise SystemExit(f"✗ {err}")
    blocks = read_blocks(src, src.name)
    try:
        know = prepare_knowledge({b["document_id"] for b in blocks})
    except FileNotFoundError as e:
        raise SystemExit(f"✗ {e}")
    print(f"Đọc {src.name}: {len(blocks)} block nội dung | kiến thức: {know['pool_size']} block đã gán, "
          f"{len(know['cards'])} thẻ")
    cache = OUT / "llm_raw_sentences" / src.stem
    screened = set()
    if a.llm_screen and not a.no_llm:
        screened = llm_screen(blocks, a.backend, a.model, cache, workers=a.workers)
        print(f"Sàng lọc LLM: {len(screened)} block có nội dung môi trường")
    kept = filter_blocks(blocks, know, a.env_threshold, screened)[:a.max_blocks or None]
    by_block = split_blocks(kept, know, a.query_type, a.fuse_baseline)
    print(f"Tầng A: {len(kept)}/{len(blocks)} block môi trường -> {sum(map(len, by_block.values()))} câu")

    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = ex.map(lambda b: label_block(b, by_block.get(b["sample_id"], []), know, a.backend, a.model,
                                            not a.no_llm, cache, a.all_codes), kept)
        for i, res in enumerate(jobs, 1):
            rows += res
            if i % 5 == 0 or i == len(kept):
                print(f"  ... {i}/{len(kept)} block ({time.time() - t0:.0f}s)", flush=True)
    sent_df = pd.DataFrame(rows)

    # In kết quả ra màn hình: mỗi block môi trường, các câu có nhãn
    for bid, g in (sent_df.groupby("block_id", sort=False) if len(sent_df) else []):
        g = g[g["label_level"] != "NONE"]
        if g.empty:
            continue
        print(f"\n■ {bid} (trang {g['page'].iloc[0]})")
        for _, r in g.iterrows():
            tag = r["gri_disclosure"] or r["gri_standard"] or "ENV"
            flag = "  ⚠ " + r["review_reason"] if r["needs_review"] else ""
            print(f"  [{tag:9}] ({r['confidence']:.2f}) {r['text'][:150]}{flag}")
    lv = Counter(sent_df["label_level"]) if len(sent_df) else {}
    print(f"\nXong ({time.time() - t0:.0f}s). {len(sent_df)} câu: {dict(lv)} | "
          f"cần duyệt: {int(sent_df['needs_review'].sum()) if len(sent_df) else 0}")

    if a.save_excel:
        label = "baseline" if a.no_llm else (a.model or a.backend)
        out_dir = Path(a.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = src.name.replace(".output.xlsx", "").replace(".xlsx", "")
        f_blocks, f_sents = out_dir / f"{stem}.gri_labeled.xlsx", out_dir / f"{stem}.gri_sentences.xlsx"
        write_blocks_copy(src, f_blocks, block_labels(blocks, sent_df, by_block, label))
        write_sentences(f_sents, sent_df, src.name, label, len(blocks), len(kept))
        print(f"  Đã lưu Excel: {f_blocks}\n                {f_sents}")


YELLOW = PatternFill("solid", fgColor="FFF2CC")


def write_blocks_copy(src, dst, block_label):
    """Bản sao file gốc: giữ nguyên sheet và thứ tự, chỉ điền 6 cột nhãn sau table_json trong sheet Blocks."""
    shutil.copy(src, dst)
    wb = load_workbook(dst)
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


def write_sentences(dst, sent_df, src_name, label, n_blocks, n_kept):
    summary = []
    if len(sent_df):
        for code, g in sent_df[sent_df["gri_disclosure"] != ""].groupby("gri_disclosure"):
            summary.append({"mức": "DISCLOSURE", "nhãn": code, "số câu": len(g),
                            "trang": ", ".join(map(str, sorted(set(g["page"]))[:10])),
                            "ví dụ": g["text"].iloc[0][:200]})
        for code, g in sent_df[(sent_df["label_level"] == "STANDARD")].groupby("gri_standard"):
            summary.append({"mức": "STANDARD", "nhãn": code, "số câu": len(g),
                            "trang": ", ".join(map(str, sorted(set(g["page"]))[:10])), "ví dụ": g["text"].iloc[0][:200]})
        for lvl in ("ENV", "NONE"):
            g = sent_df[sent_df["label_level"] == lvl]
            summary.append({"mức": lvl, "nhãn": "-", "số câu": len(g), "trang": "", "ví dụ": ""})
    info = pd.DataFrame([{"Mục": k, "Giá trị": v} for k, v in [
        ("File đầu vào", src_name), ("Model", label), ("Số block nội dung", n_blocks),
        ("Số block vào bước gán theo câu", n_kept), ("Số câu", len(sent_df)),
        ("Số câu cần duyệt", int(sent_df["needs_review"].sum()) if len(sent_df) else 0)]])
    with pd.ExcelWriter(dst, engine="openpyxl") as w:
        sent_df.to_excel(w, sheet_name="Sentences", index=False)
        pd.DataFrame(summary).to_excel(w, sheet_name="Summary", index=False)
        info.to_excel(w, sheet_name="Info", index=False)
    wb = load_workbook(dst)
    ws = wb["Sentences"]
    if len(sent_df):
        rcol = list(sent_df.columns).index("needs_review")
        for row in ws.iter_rows(min_row=2):
            if row[rcol].value:
                for c in row:
                    c.fill = YELLOW
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"
    for letter, width in {"I": 70, "N": 50, "T": 40}.items():
        ws.column_dimensions[letter].width = width
    wb.save(dst)


if __name__ == "__main__":
    main()

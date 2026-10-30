"""Bước 0 - D1: PDF báo cáo thường niên -> Excel sheet "Blocks".

Mỗi dòng là một block ngữ nghĩa (đoạn văn hoặc bảng), có:
  document_id, block_id = <MÃ>_<NĂM>_AR_p<trang>_b<thứ tự>, page, chapter, section_title,
  subsection_title, content_type, previous_text, text, next_text, cờ chất lượng.

- Tiêu đề được nhận diện theo cỡ chữ so với thân bài (chương > mục > mục con).
- Bảng được tìm bằng PyMuPDF find_tables() và duỗi thành text "ô | ô" (mục 13).
- Đoạn dài được cắt ở ranh giới câu, tối đa 5 câu (mục 14).
- Cờ chất lượng: low_diacritics (nghi mất dấu), garbled (ký tự lạ), too_short.

Dùng:
  python -m vigri.d1_extract data/pdf/ACG_2025_AR.pdf --company ACG --year 2025
"""
import argparse
import re
import statistics
import unicodedata
from pathlib import Path

import pandas as pd
import pymupdf

from vigri.common import RAW

VI_CHARS = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
MAX_SENTENCES = 5


def diacritic_ratio(text):
    """Tỷ lệ ký tự có dấu tiếng Việt trên chữ cái. Văn bản tiếng Việt bình thường ~ 0.15-0.35."""
    letters = [c for c in unicodedata.normalize("NFC", text.lower()) if c.isalpha()]
    return sum(c in VI_CHARS for c in letters) / len(letters) if letters else 0.0


def quality_flags(text):
    letters = sum(c.isalpha() for c in text)
    odd = sum(1 for c in text if unicodedata.category(c) in ("Co", "Cn") or c == "�")
    return {
        "diacritic_ratio": round(diacritic_ratio(text), 3),
        "low_diacritics": letters > 40 and diacritic_ratio(text) < 0.05,
        "garbled": odd > 0 or (len(text) > 20 and letters / max(len(text), 1) < 0.3),
        "too_short": len(text) < 30,
    }


def split_sentences(text, max_sent=MAX_SENTENCES):
    """Cắt đoạn dài ở ranh giới câu, mỗi phần tối đa max_sent câu (mục 14)."""
    sents = re.split(r"(?<=[.!?])\s+(?=[A-ZĐÀ-Ỹ0-9\"“(])", text)
    return [" ".join(sents[i:i + max_sent]) for i in range(0, len(sents), max_sent)]


def table_to_text(page, table):
    """Đọc chữ theo vùng từng ô (giữ khoảng trắng tốt hơn table.extract())."""
    lines = []
    for row in table.rows:
        cells = [re.sub(r"\s+", " ", page.get_text("text", clip=pymupdf.Rect(c)) if c else "").strip()
                 for c in row.cells]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def extract(pdf_path, company, year, min_heading_ratio=1.2):
    doc = pymupdf.open(pdf_path)

    # 1) Cỡ chữ thân bài = trung vị cỡ chữ của mọi span
    sizes = [round(s["size"], 1) for p in doc for b in p.get_text("dict")["blocks"] if b["type"] == 0
             for l in b["lines"] for s in l["spans"] if s["text"].strip()]
    body = statistics.median(sizes) if sizes else 10
    heading_sizes = sorted({s for s in sizes if s >= body * min_heading_ratio}, reverse=True)
    level_of = {s: min(i, 2) for i, s in enumerate(heading_sizes)}  # 0 = chương, 1 = mục, 2 = mục con

    raw, chapter, section, subsection = [], "", "", ""
    for pno, page in enumerate(doc, 1):
        tables = page.find_tables().tables if hasattr(page, "find_tables") else []
        t_rects = [pymupdf.Rect(t.bbox) for t in tables]
        items = [(pymupdf.Rect(t.bbox).y0, "table", t) for t in tables]
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0 or any(pymupdf.Rect(b["bbox"]).intersects(r) for r in t_rects):
                continue
            items.append((b["bbox"][1], "text", b))
        for _, kind, obj in sorted(items, key=lambda x: x[0]):
            if kind == "table":
                text = table_to_text(page, obj)
                if text:
                    raw.append((pno, chapter, section, subsection, "table", text))
                continue
            spans = [s for l in obj["lines"] for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = re.sub(r"\s+", " ", " ".join(s["text"] for s in spans)).strip()
            size = max(round(s["size"], 1) for s in spans)
            if size in level_of and len(text) < 150:          # tiêu đề
                lvl = level_of[size]
                if lvl == 0:
                    chapter, section, subsection = text, "", ""
                elif lvl == 1:
                    section, subsection = text, ""
                else:
                    subsection = text
                continue
            for part in split_sentences(text):
                raw.append((pno, chapter, section, subsection, "paragraph", part))

    rows, counter = [], {}
    for i, (pno, ch, sec, sub, ctype, text) in enumerate(raw):
        counter[pno] = counter.get(pno, 0) + 1
        rows.append({
            "document_id": f"{company}_{year}_AR",
            "block_id": f"{company}_{year}_AR_p{pno}_b{counter[pno]}",
            "page": pno,
            "chapter": ch,
            "section_title": sec,
            "subsection_title": sub,
            "content_type": ctype,
            "previous_text": raw[i - 1][5] if i > 0 else "",
            "text": text,
            "next_text": raw[i + 1][5] if i + 1 < len(raw) else "",
            **quality_flags(text),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--company", required=True, help="mã chứng khoán, vd ACG")
    ap.add_argument("--year", required=True)
    ap.add_argument("--out", default=None, help="mặc định data/raw/<MÃ>_<NĂM>_blocks.xlsx")
    a = ap.parse_args()

    df = extract(a.pdf, a.company, a.year)
    out = Path(a.out) if a.out else RAW / f"{a.company}_{a.year}_blocks.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out) as w:
        df.to_excel(w, sheet_name="Blocks", index=False)
    print(f"{len(df)} block ({(df.content_type == 'table').sum()} bảng) -> {out}")
    print("Cờ chất lượng:", {k: int(df[k].sum()) for k in ["low_diacritics", "garbled", "too_short"]})


if __name__ == "__main__":
    main()

"""Hàm dùng chung cho pipeline ViGRI-RAG (D2 -> D5).

Cấu trúc file theo mục 11 của "Đề xuất định dạng dữ liệu ViGRI-RAG".
"""
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
KB = ROOT / "kb"
OUT = ROOT / "outputs"

# Mục 11: tên file chuẩn
F_SAMPLES = PROC / "samples.jsonl"
F_TRAIN, F_VAL, F_TEST = PROC / "train.jsonl", PROC / "validation.jsonl", PROC / "test.jsonl"
F_STANDARDS = KB / "gri_env_standards.json"          # nguồn viết tay (normative)
F_KNOWLEDGE = KB / "gri_knowledge.jsonl"
F_RETRIEVAL = OUT / "retrieval_results.jsonl"
F_PRED = OUT / "predictions.jsonl"
F_FINAL = OUT / "final_records.jsonl"
F_METRICS = OUT / "metrics.json"
F_PER_LABEL = OUT / "per_label_metrics.csv"
F_ERRORS = OUT / "error_analysis.csv"

DISCLOSURE_RE = re.compile(r"GRI\s*(30[1-8])-(\d+)")
STANDARD_RE = re.compile(r"GRI\s*(30[1-8])(?!-\d)")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_disclosures(cell):
    """'GRI 303-3; GRI 303-1' -> ['GRI 303-3', 'GRI 303-1'] (giữ thứ tự, bỏ trùng)."""
    if not isinstance(cell, str):
        return []
    out = [f"GRI {a}-{b}" for a, b in DISCLOSURE_RE.findall(cell)]
    return list(dict.fromkeys(out))


def parse_standards(cell):
    if not isinstance(cell, str):
        return []
    return list(dict.fromkeys(f"GRI {a}" for a in re.findall(r"GRI\s*(30[1-8])", cell)))


def to_standard(code):
    """'GRI 303-3' -> 'GRI 303' (mức Standard, xem ô vàng cuối tài liệu)."""
    return code.split("-")[0]


def parse_evidence(cell):
    """'GRI 303-3: «a» | «b»\\nGRI 303-1: «c»' -> {'GRI 303-3': ['a','b'], 'GRI 303-1': ['c']}."""
    if not isinstance(cell, str):
        return {}
    ev = {}
    for line in cell.splitlines():
        m = re.match(r"\s*(GRI\s*30[1-8](?:-\d+)?)\s*:\s*(.*)", line)
        if not m:
            continue
        code = re.sub(r"\s+", " ", m.group(1))
        ev.setdefault(code, []).extend(s.strip() for s in re.findall(r"«(.*?)»", m.group(2)) if s.strip())
    return ev


def norm_text(s):
    """Chuẩn hóa để so khớp evidence ⊆ target: Unicode NFC, gộp khoảng trắng, chữ thường."""
    s = unicodedata.normalize("NFC", s or "")
    s = s.replace(" ", " ").replace("…", "...")
    return re.sub(r"\s+", " ", s).strip().lower()


def is_substring(evidence, target):
    """Mục 9.1: Evidence ⊆ TargetText."""
    e = norm_text(evidence).rstrip(".…").strip()
    return bool(e) and e in norm_text(target)


def char_ngrams(s, n=3):
    s = norm_text(s)
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 0))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
GENERAL_HINTS = ["chung chung", "tuyên bố chung", "cam kết", "định hướng", "mục tiêu dài hạn", "không cụ thể",
                 "general", "commitment"]


def clean_reason(text):
    """Lý do của LLM phải là tiếng Việt. Model Qwen đôi khi viết tiếng Trung -> ẩn đi.
    Trả về (lý do đã làm sạch, True nếu đã bị ẩn)."""
    text = str(text or "").strip()
    if CJK_RE.search(text):
        return "(model viết lý do bằng tiếng Trung - đã ẩn)", True
    return text, False


def reason_says_general(text):
    """Lý do tự nói câu là chung chung/cam kết -> mâu thuẫn nếu nhãn lại là mã hoặc nhánh GRI."""
    t = norm_text(text)
    return any(h in t for h in GENERAL_HINTS)

"""Hàm dùng chung của VEGA: đường dẫn, đọc/ghi JSONL, đọc nhãn GRI, chuẩn hóa văn bản."""
import gzip
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"                          # Excel đã gán nhãn của nhóm (sheet Blocks)
PROC = ROOT / "data" / "processed"
KB = ROOT / "kb"
OUT = ROOT / "outputs"

F_SAMPLES = PROC / "samples.jsonl.gz"                # mọi block đã gán nhãn, dựng từ data/raw (vigri.d2_dataset)
F_TRAIN = PROC / "train.jsonl.gz"                    # split theo doanh nghiệp, không trùng group
F_VALIDATION = PROC / "validation.jsonl.gz"
F_CALIBRATION = PROC / "calibration.jsonl.gz"        # chỉ fit hậu kiểm xác suất; không chọn threshold
F_TEST = PROC / "test.jsonl.gz"
F_SPLIT_MANIFEST = PROC / "split_manifest.json"
F_DATA_QUALITY_REPORT = PROC / "data_quality_report.json"
F_GRI_LIBRARY = KB / "Thu_vien_GRI_32_ma.xlsx"       # canonical runtime taxonomy source
F_STANDARDS = KB / "gri_env_standards.json"          # synchronized runtime taxonomy
F_CONTRASTS = KB / "gri_contrasts.json"              # các cặp mã dễ nhầm, dùng trong prompt và audit
F_TAXONOMY_AUDIT = ROOT / "reports" / "taxonomy_audit.json"
def active_baseline_report_path(reports_dir=None, release_path=None, manifest_path=None):
    """Return the benchmark artifact matching the active corpus release and data hashes.

    The generic ``baseline_report.json`` may be a historical snapshot. Runtime policy
    must never silently load thresholds from a different immutable corpus release.
    """
    reports_dir = Path(reports_dir or (ROOT / "reports"))
    release_path = Path(release_path or (PROC / "corpus_release.json"))
    manifest_path = Path(manifest_path or (PROC / "corpus_manifest.json"))
    fallback = reports_dir / "baseline_report_current.json"
    try:
        release_id = json.loads(release_path.read_text(encoding="utf-8")).get("release_id")
    except (OSError, ValueError, TypeError):
        return fallback
    if not release_id:
        return fallback
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_samples = manifest.get("artifact", {}).get("sha256")
        taxonomy = manifest.get("taxonomy", {})
        expected_taxonomy = taxonomy.get("sha256")
        expected_library = taxonomy.get("canonical_library_sha256")
    except (OSError, ValueError, TypeError):
        expected_samples = None

    matches = []
    for candidate in reports_dir.glob("baseline_report*.json"):
        try:
            report = json.loads(candidate.read_text(encoding="utf-8"))
            provenance = report.get("corpus_provenance", {})
        except (OSError, ValueError, TypeError):
            continue
        if provenance.get("release_id") != release_id:
            continue
        if expected_samples and provenance.get("samples_sha256") != expected_samples:
            continue
        if expected_taxonomy and provenance.get("taxonomy_sha256") != expected_taxonomy:
            continue
        if expected_library and provenance.get("canonical_library_sha256") != expected_library:
            continue
        matches.append(candidate)
    if not matches:
        return fallback
    return max(matches, key=lambda path: (path.stat().st_mtime_ns, path.name))


F_BASELINE_REPORT = active_baseline_report_path()
F_RARE_LABEL_QUEUE = ROOT / "data" / "qa" / "rare_label_adjudication_queue_2026-12-16.csv"
F_EXTERNAL_HOLDOUT_MANIFEST = PROC / "external_holdout_manifest.json"


def load_standards():
    """Ensure runtime taxonomy follows the canonical workbook, then return it."""
    from vigri.sync_gri_library import ensure_synced

    return ensure_synced()

DISCLOSURE_RE = re.compile(r"GRI\s*(30[1-8])-(\d+)")


def external_holdout_ids():
    """Document ID chỉ dùng demo giao diện; không đọc nội dung các file holdout."""
    if not F_EXTERNAL_HOLDOUT_MANIFEST.exists():
        return set()
    payload = json.loads(F_EXTERNAL_HOLDOUT_MANIFEST.read_text(encoding="utf-8"))
    return {str(x).strip() for x in payload.get("document_ids", []) if str(x).strip()}


def assert_no_external_holdout_records(records, source="corpus"):
    forbidden = external_holdout_ids()
    leaked = sorted({str(r.get("document_id", "")).strip() for r in records} & forbidden)
    if leaked:
        raise ValueError(f"Phát hiện external interface holdout trong {source}: {leaked}")


def assert_no_external_holdout_paths(paths, source="data/raw"):
    """Fail trước khi mở workbook nếu tên file chứa document ID bị khóa."""
    forbidden = external_holdout_ids()
    leaked = sorted({doc for path in paths for doc in forbidden if doc.lower() in Path(path).stem.lower()})
    if leaked:
        raise ValueError(f"Phát hiện external interface holdout trong {source}: {leaked}")


def _open_text(path, mode):
    """File .gz được nén/giải nén tự động."""
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_jsonl(path):
    with _open_text(path, "r") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _open_text(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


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
    """Evidence ⊆ TargetText: bằng chứng phải nằm nguyên văn trong đoạn."""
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
    """Lý do của LLM phải là tiếng Việt. Model nhỏ đôi khi viết tiếng Trung -> ẩn đi.
    Trả về (lý do đã làm sạch, True nếu đã bị ẩn)."""
    text = str(text or "").strip()
    if CJK_RE.search(text):
        return "(model viết lý do bằng tiếng Trung - đã ẩn)", True
    return text, False


def reason_says_general(text):
    """Lý do tự nói câu là chung chung/cam kết -> mâu thuẫn nếu nhãn lại là mã hoặc nhánh GRI."""
    t = norm_text(text)
    return any(h in t for h in GENERAL_HINTS)

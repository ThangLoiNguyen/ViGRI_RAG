"""D2: Excel đã gán nhãn (sheet "Blocks") -> bản ghi block chuẩn (JSONL) + kiểm tra dữ liệu.

Hàm blocks_to_records được dùng cho cả file đã gán nhãn (dựng kiến thức) và file mới cần gán nhãn
(vigri.label_excel). Chạy module này để dựng lại data/processed/samples.jsonl.gz từ data/raw:

    python -m vigri.d2_dataset
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from vigri.common import (F_DATA_QUALITY_REPORT, F_SAMPLES, F_STANDARDS, PROC, RAW, is_substring, parse_disclosures,
                          parse_evidence, parse_standards, write_jsonl,
                          assert_no_external_holdout_paths, assert_no_external_holdout_records)


def clean(v):
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).strip()


def to_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in {"true", "1", "yes", "x", "có"}
    return None if v is None or pd.isna(v) else bool(v)


HEADING_RE = re.compile(r"^(heading|section_header|title)", re.I)
DOCUMENT_ID_ALIASES = ("o", "doc_id", "document")


def normalize_columns(df, fname=""):
    """Chuẩn hóa lỗi schema nhỏ như VNM_2025: cột `o` thực chất là document_id.

    Chỉ đổi tên alias khi giá trị không rỗng và phù hợp với tiền tố block_id; nếu
    không đủ bằng chứng thì báo lỗi thay vì âm thầm đoán schema.
    """
    if "document_id" in df:
        return df
    for alias in DOCUMENT_ID_ALIASES:
        if alias not in df:
            continue
        vals = df[alias].dropna().astype(str).str.strip()
        block_ids = df.loc[vals.index, "block_id"].fillna("").astype(str) if "block_id" in df else None
        if len(vals) and block_ids is not None and all(b.startswith(v + "_block_") for v, b in zip(vals, block_ids)):
            return df.rename(columns={alias: "document_id"})
    raise ValueError(f"{fname or 'Blocks'}: thiếu cột document_id và không có alias an toàn")


def parse_label_confidence(note, labels):
    """Lấy HIGH/MEDIUM/LOW theo từng disclosure từ cột note của bộ V3."""
    if not isinstance(note, str):
        return {}
    m = re.search(r"confidence_per_label\s*=\s*(\{.*?\})", note)
    if m:
        try:
            raw = json.loads(m.group(1))
            return {c: str(raw[c]).upper() for c in labels if c in raw}
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    m = re.search(r"\bconfidence\s*=\s*(HIGH|MEDIUM|LOW)\b", note, re.I)
    return {c: m.group(1).upper() for c in labels} if m else {}


def parse_evidence_blocks(cell):
    """Như parse_evidence, nhận thêm dòng 'ENV: «...»' (môi trường chung, không có mã)."""
    ev = parse_evidence(cell)
    if isinstance(cell, str):
        for line in cell.splitlines():
            m = re.match(r"\s*ENV\s*:\s*(.*)", line)
            if m:
                ev.setdefault("ENV", []).extend(s.strip() for s in re.findall(r"«(.*?)»", m.group(1)) if s.strip())
    return ev


def table_json_to_text(cell):
    """Duỗi bảng thành text 'ô | ô' mỗi hàng một dòng."""
    try:
        t = json.loads(cell)
    except Exception:
        return ""
    rows = [t.get("columns", [])] + t.get("rows", [])
    return "\n".join(" | ".join(str(c) for c in row) for row in rows if any(str(c).strip() for c in row))


def blocks_to_records(df, fname="", labeled_only=True):
    """Đọc sheet Blocks (6 cột nhãn sau table_json: is_environmental, gri_standard, gri_disclosure,
    evidence, needs_review, note). Bỏ dòng tiêu đề và dòng is_environmental để trống (chưa gán).
    previous/next_text lấy từ block nội dung liền kề theo reading_order."""
    df = normalize_columns(df.copy(), fname)
    tj = df["table_json"] if "table_json" in df else [None] * len(df)
    df["_text"] = [clean(t) or table_json_to_text(j) for t, j in zip(df["text"], tj)]
    df = df[~df["content_type"].astype(str).str.match(HEADING_RE)]
    df = df[df["_text"] != ""].sort_values(["document_id", "reading_order"])
    records = []
    for doc, g in df.groupby("document_id", sort=False):
        rows = g.to_dict("records")
        parts = str(doc).split("_")
        for i, r in enumerate(rows):
            env = to_bool(r.get("is_environmental"))
            if env is None and labeled_only:      # chưa gán (vd phần tiếng Anh) -> chỉ dùng làm ngữ cảnh
                continue
            labels = parse_disclosures(r.get("gri_disclosure"))
            stds = parse_standards(r.get("gri_standard"))
            label_confidence = parse_label_confidence(clean(r.get("note")), labels)
            if env is None:
                labels, stds = [], []
            ctype = "table" if str(r["content_type"]).startswith("table") else "paragraph"
            heading = clean(r.get("heading"))
            records.append({
                "sample_id": clean(r["block_id"]),
                "document_id": clean(doc),
                "company_id": parts[0],
                "report_year": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None,
                "page": int(r["page"]) if clean(r.get("page")) else None,
                "chapter": clean(r.get("chapter")),
                "section_title": clean(r.get("section")) or clean(r.get("chapter")),
                "target_text": r["_text"],
                "is_environmental": (bool(env) or bool(labels)) if env is not None else None,
                "labels": labels,
                "labels_standard": sorted({l.split("-")[0] for l in labels} | set(stds)),
                "label_confidence": label_confidence,
                "evidence": parse_evidence_blocks(r.get("evidence")),
                "subsection_title": clean(r.get("subsection")) or (heading if not heading.replace(".0", "").isdigit() else ""),
                "previous_text": rows[i - 1]["_text"] if i > 0 else "",
                "next_text": rows[i + 1]["_text"] if i + 1 < len(rows) else "",
                "content_type": ctype,
                "block_type": clean(r["content_type"]),
                "table_part": None,
                "annotations": [{"annotator": "A00", "is_environmental": env, "labels": labels,
                                 "labels_standard": stds, "note": clean(r.get("note"))}],
                "annotation_status": "needs_review" if to_bool(r.get("needs_review")) else "annotated",
                "needs_review": bool(to_bool(r.get("needs_review"))),
                "source_ref": {"file": fname, "block_id": clean(r["block_id"]), "reading_order": int(r["reading_order"]),
                               "page": r.get("page")},
            })
    return records


def validate(records, valid_codes):
    """Kiểm tra dữ liệu đã gán nhãn: mã hợp lệ, evidence ⊆ target, ID trùng, đoạn quá dài."""
    issues = []
    for sid, n in Counter(r["sample_id"] for r in records).items():
        if n > 1:
            issues.append({"sample_id": sid, "type": "duplicate_id", "detail": n})
    for r in records:
        sid = r["sample_id"]
        for l in r["labels"]:
            if l not in valid_codes:
                issues.append({"sample_id": sid, "type": "invalid_label", "detail": l})
        if not r["is_environmental"] and r["labels"]:
            issues.append({"sample_id": sid, "type": "negative_with_labels", "detail": r["labels"]})
        for code, spans in r["evidence"].items():
            for s in spans:
                if not is_substring(s, r["target_text"]):
                    issues.append({"sample_id": sid, "type": "evidence_not_in_target", "detail": f"{code}: {s[:80]}"})
        if not r["target_text"]:
            issues.append({"sample_id": sid, "type": "empty_target", "detail": ""})
        n_sent = len(re.findall(r"[.!?](\s|$)", r["target_text"]))
        if r["content_type"] == "paragraph" and n_sent > 5:  # khuyến nghị 1-5 câu
            issues.append({"sample_id": sid, "type": "target_over_5_sentences", "detail": n_sent})
    return issues


def read_excel_dir(folder):
    """Đọc sheet Blocks của mọi file Excel đã gán nhãn trong một thư mục."""
    records = []
    files = sorted(p for p in Path(folder).glob("*.xlsx") if not p.name.startswith("~$"))
    assert_no_external_holdout_paths(files, str(folder))
    if not files:
        print(f"⚠ Không có file .xlsx trong {folder}")
    for f in files:
        if "Blocks" not in pd.ExcelFile(f).sheet_names:
            print(f"Bỏ qua {f.name}: không có sheet Blocks")
            continue
        recs = blocks_to_records(pd.read_excel(f, sheet_name="Blocks"), f.name)
        print(f"Đọc {f.name}: {len(recs)} block đã gán ({sum(r['is_environmental'] for r in recs)} môi trường)")
        for r in recs:
            r["source_file"] = f.name
        records += recs
    return records


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_corpus_manifest(records, files, standards, source_dir):
    """Record exact source, taxonomy, holdout and generated artifact fingerprints."""
    from datetime import datetime, timezone

    root = RAW.parent.parent
    resolved_source = Path(source_dir).resolve()
    release_path = PROC / "corpus_release.json"
    if resolved_source == RAW.resolve():
        release = json.loads(release_path.read_text(encoding="utf-8"))
    else:
        release = {
            "release_id": None,
            "status": "unreleased_custom_input",
            "source_batch": resolved_source.name,
            "label_status": "unverified",
            "gold_evaluation_set": False,
            "gold_audit_required_for_training": False,
        }
    try:
        source_display = resolved_source.relative_to(root).as_posix()
    except ValueError:
        source_display = f"external:{resolved_source.name}"
    records_per_file = Counter(record["source_file"] for record in records)
    label_counts = Counter(code for record in records for code in record["labels"])
    holdout_dir = root / "test_file"
    holdouts = sorted(p for p in holdout_dir.glob("*.xlsx") if not p.name.startswith("~$"))
    manifest = {
        **release,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "directory": source_display,
            "batch": release.get("source_batch"),
            "files": [{
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "records": records_per_file.get(path.name, 0),
            } for path in files],
        },
        "excluded_external_holdout": [{
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        } for path in holdouts],
        "taxonomy": {
            "path": F_STANDARDS.relative_to(root).as_posix(),
            "sha256": sha256_file(F_STANDARDS),
            "active_codes": [item["gri_code"] for item in standards],
        },
        "dataset": {
            "records": len(records),
            "source_files": len(files),
            "source_files_with_records": len(records_per_file),
            "documents": len({record["document_id"] for record in records}),
            "companies": len({record["company_id"] for record in records}),
            "environmental": sum(bool(record["is_environmental"]) for record in records),
            "disclosure_records": sum(bool(record["labels"]) for record in records),
            "label_occurrences": dict(sorted(label_counts.items())),
        },
        "artifact": {
            "path": F_SAMPLES.relative_to(root).as_posix(),
            "size_bytes": F_SAMPLES.stat().st_size,
            "sha256": sha256_file(F_SAMPLES),
        },
    }
    (PROC / "corpus_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Dựng data/processed/samples.jsonl.gz từ các file Excel đã gán nhãn")
    ap.add_argument("--raw-dir", default=str(RAW), help="thư mục chứa Excel đã gán nhãn (mặc định data/raw)")
    a = ap.parse_args()

    records = read_excel_dir(Path(a.raw_dir))
    assert_no_external_holdout_records(records, str(a.raw_dir))
    dup = [sid for sid, n in Counter(r["sample_id"] for r in records).items() if n > 1]
    if dup:
        print(f"⚠ {len(dup)} block_id trùng giữa các file (vd {dup[:3]}): kiểm tra file nào bị chép hai lần")
    valid = {c["gri_code"] for c in json.loads(F_STANDARDS.read_text(encoding="utf-8"))}
    issues = validate(records, valid)
    confidence_occurrences = Counter(
        str(level).upper()
        for r in records
        for level in (r.get("label_confidence") or {}).values()
    )
    quality = {
        "corpus_release_id": (json.loads((PROC / "corpus_release.json").read_text(encoding="utf-8")).get("release_id")
                              if Path(a.raw_dir).resolve() == RAW.resolve() else None),
        "records": len(records), "source_files_with_records": len({r["source_file"] for r in records}),
        "documents": len({r["document_id"] for r in records}),
        "environmental": sum(bool(r["is_environmental"]) for r in records),
        "disclosure_records": sum(bool(r["labels"]) for r in records),
        "label_occurrences": sum(len(r["labels"]) for r in records),
        "needs_review": sum(bool(r.get("needs_review")) for r in records),
        "confidence_occurrences": dict(confidence_occurrences),
        "label_counts": dict(sorted(Counter(code for r in records for code in r["labels"]).items())),
        "issue_counts": dict(Counter(i["type"] for i in issues)), "issues": issues,
    }
    F_DATA_QUALITY_REPORT.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    fatal = [i for i in issues if i["type"] == "invalid_label"]
    if fatal:
        codes = sorted({i["detail"] for i in fatal})
        raise SystemExit(f"✗ Dừng dựng corpus: có nhãn ngoài taxonomy runtime: {codes}. Xem {F_DATA_QUALITY_REPORT}")
    write_jsonl(F_SAMPLES, records)
    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    input_files = sorted(p for p in Path(a.raw_dir).glob("*.xlsx") if not p.name.startswith("~$"))
    write_corpus_manifest(records, input_files, standards, Path(a.raw_dir))
    print(f"{len(records)} block từ {len({r['source_file'] for r in records})} file -> {F_SAMPLES}")
    print(f"  môi trường: {sum(r['is_environmental'] for r in records)} | có mã disclosure: "
          f"{sum(bool(r['labels']) for r in records)}")
    print("Cảnh báo kiểm tra dữ liệu:", dict(Counter(i["type"] for i in issues)) or "không có")


if __name__ == "__main__":
    main()

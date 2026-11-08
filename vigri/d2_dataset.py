"""Bước 1 - D2: Excel đã gán nhãn -> JSONL chuẩn + kiểm tra + chia tập.

Ứng với các mục: 10 (record), 11 (file), 12 (annotation/adjudication),
13 (bảng), 14 (độ dài target), 15 (split theo công ty), 18 (schema tối thiểu).

Đọc mọi file .xlsx trong data/raw (hoặc --raw-dir). Với mỗi file, ưu tiên:
  sheet "Blocks" có cột gri_disclosure (định dạng gán nhãn hiện tại)  >  "<...>_label"  >  "Samples".
Dữ liệu tăng cường (data/synthetic/*.jsonl, tùy chọn) nếu có thì chỉ đưa vào TRAIN.

Dùng:
  python -m vigri.d2_dataset                                    # ACG -> test, SYN -> train
  python -m vigri.d2_dataset --train TNG STK --val MSH --test ACG
  python -m vigri.d2_dataset --raw-dir data/raw --test-dir data/test     # chia theo thư mục
  python -m vigri.d2_dataset --jsonl data/d2/ACG.jsonl data/d2/TNG.jsonl --train TNG --test ACG
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from vigri.common import (F_SAMPLES, F_STANDARDS, F_TEST, F_TRAIN, F_VAL, OUT, RAW, ROOT, is_substring,
                          parse_disclosures, parse_evidence, parse_standards, read_jsonl, write_json, write_jsonl)

SYN_DIR = ROOT / "data" / "synthetic"
RENAME = {"block_id": "sample_id", "text": "target_text"}


def clean(v):
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).strip()


def to_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in {"true", "1", "yes", "x", "có"}
    return None if v is None or pd.isna(v) else bool(v)


HEADING_RE = re.compile(r"^(heading|section_header|title)", re.I)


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
    """Mục 13: duỗi bảng thành text 'ô | ô' mỗi hàng một dòng."""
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
    df = df.copy()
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
                "is_synthetic": False,
                "source_ref": {"file": fname, "block_id": clean(r["block_id"]), "reading_order": int(r["reading_order"]),
                               "page": r.get("page")},
            })
    return records


def sentences_to_records(df, fname=""):
    """Đọc file nhãn THEO CÂU (sheet Sentences do vigri.label_excel tạo, sau khi người đã duyệt).
    previous/next_text = câu liền kề trong cùng tài liệu."""
    df = df[df["is_environmental"].map(to_bool).notna()].sort_values("sentence_id")
    records = []
    for doc, g in df.groupby("document_id", sort=False):
        rows = g.to_dict("records")
        parts = str(doc).split("_")
        for i, r in enumerate(rows):
            labels = parse_disclosures(r.get("gri_disclosure"))
            stds = parse_standards(r.get("gri_standard"))
            env = to_bool(r.get("is_environmental"))
            records.append({
                "sample_id": clean(r["sentence_id"]), "document_id": clean(doc), "company_id": parts[0],
                "report_year": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None,
                "page": int(r["page"]) if clean(r.get("page")) else None, "chapter": clean(r.get("chapter")),
                "section_title": clean(r.get("section")) or clean(r.get("chapter")),
                "subsection_title": clean(r.get("subsection")), "target_text": clean(r["text"]),
                "is_environmental": bool(env) or bool(labels), "labels": labels,
                "labels_standard": sorted({l.split("-")[0] for l in labels} | set(stds)),
                "evidence": parse_evidence_blocks(r.get("evidence")),
                "previous_text": clean(rows[i - 1]["text"]) if i else "",
                "next_text": clean(rows[i + 1]["text"]) if i + 1 < len(rows) else "",
                "content_type": "table" if str(r.get("content_type")).startswith("table") else "paragraph",
                "block_type": clean(r.get("content_type")), "table_part": None, "granularity": "sentence",
                "annotations": [{"annotator": "model+A00", "is_environmental": env, "labels": labels,
                                 "labels_standard": stds, "note": clean(r.get("note"))}],
                "annotation_status": "needs_review" if to_bool(r.get("needs_review")) else "annotated",
                "needs_review": bool(to_bool(r.get("needs_review"))), "is_synthetic": False,
                "source_ref": {"file": fname, "block_id": clean(r.get("block_id")), "page": r.get("page")},
            })
    return records


def pick_sheet(path):
    sheets = pd.ExcelFile(path).sheet_names
    if "Sentences" in sheets and "label_level" in pd.read_excel(path, sheet_name="Sentences", nrows=0).columns:
        return "Sentences"
    if "Blocks" in sheets and "gri_disclosure" in pd.read_excel(path, sheet_name="Blocks", nrows=0).columns:
        return "Blocks"
    labeled = [s for s in sheets if s.endswith("_label")]
    if labeled:
        return labeled[0]
    return "Samples" if "Samples" in sheets else None


def row_to_record(r):
    g = lambda k: r.get(k)
    sid = clean(g("sample_id"))                       # ACG_2025_00507 hoặc ACG_2025_AR_p73_b2
    company, year = sid.split("_")[:2]
    m = re.match(r"(\w+)(?:\s*\((\d+)/(\d+)\))?", clean(g("content_type")) or "paragraph")

    # Mục 12: giữ nhãn riêng của từng annotator, không ghi đè
    annotations = [{
        "annotator": "A00",
        "is_environmental": to_bool(g("is_environmental (A00)")),
        "labels": parse_disclosures(g("labels (A00)")),
        "labels_standard": parse_standards(g("labels_standard (A00)")),
        "note": clean(g("note (A00)")),
    }]
    if clean(g("A01_labels")) or to_bool(g("A01_is_environmental")) is not None:
        annotations.append({"annotator": "A01", "is_environmental": to_bool(g("A01_is_environmental")),
                            "labels": parse_disclosures(g("A01_labels")), "note": clean(g("A01_note"))})

    if clean(g("gold_labels")) or to_bool(g("gold_is_environmental")) is not None:
        gold_env, gold = to_bool(g("gold_is_environmental")), parse_disclosures(g("gold_labels"))
    else:  # chưa adjudicate: tạm dùng A00, trạng thái giữ nguyên
        gold_env, gold = annotations[0]["is_environmental"], annotations[0]["labels"]

    return {
        # --- Gold sample (mục 18)
        "sample_id": sid,
        "document_id": clean(g("document_id")) or f"{company}_{year}_AR",
        "company_id": company,
        "report_year": int(year) if year.isdigit() else None,
        "page": int(g("page")) if clean(g("page")) else None,
        "chapter": clean(g("chapter")),
        "section_title": clean(g("section_title")),
        "target_text": clean(g("target_text")),
        "is_environmental": bool(gold_env) or bool(gold),
        "labels": gold,
        "labels_standard": sorted({l.split("-")[0] for l in gold} | set(annotations[0]["labels_standard"])),
        "evidence": parse_evidence(g("evidence (A00)")),
        # --- Context (mục 4, 18)
        "subsection_title": clean(g("subsection_title")),
        "previous_text": clean(g("previous_text")),
        "next_text": clean(g("next_text")),
        # --- Mục 13: bảng
        "content_type": m.group(1),
        "table_part": f"{m.group(2)}/{m.group(3)}" if m.group(2) else None,
        # --- Audit (mục 12, 18)
        "annotations": annotations,
        "annotation_status": clean(g("annotation_status")) or "pre_annotated",
        "needs_review": bool(to_bool(g("needs_review")) or to_bool(g("needs_human_review"))),
        "is_synthetic": False,
        "source_ref": {"anchor": clean(g("anchor")), "block_ids": clean(g("block_ids")), "page": g("page")},
    }


def first(r, *keys, default=None):
    for k in keys:
        if k in r and r[k] not in (None, "", []):
            return r[k]
    return default


def load_external_jsonl(path):
    """Đọc JSONL D2 có sẵn của nhóm, tự nhận diện tên trường, đưa về schema chuẩn (mục 18).
    Thiếu previous/next_text thì lấy từ block liền kề trong cùng document."""
    recs = []
    for r in read_jsonl(path):
        sid = str(first(r, "sample_id", "block_id", "id"))
        raw_labels = first(r, "gold_labels", "labels", "gri_disclosure", "gri_labels", default=[])
        labels = parse_disclosures("; ".join(raw_labels) if isinstance(raw_labels, list) else raw_labels)
        ev = first(r, "evidence", default={})
        if isinstance(ev, str):
            ev = parse_evidence(ev) or ({labels[0]: [ev]} if labels else {})
        elif isinstance(ev, list):
            ev = {labels[0]: ev} if labels else {}
        env = first(r, "gold_is_environmental", "is_environmental")
        page = first(r, "page")
        m = re.search(r"_p(\d+)_b(\d+)", sid)
        parts = sid.split("_")
        doc = first(r, "document_id", "doc_id", default=re.sub(r"_p\d+_b\d+$", "", sid))
        recs.append({
            "sample_id": sid, "document_id": doc, "company_id": first(r, "company_id", default=parts[0]),
            "report_year": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None,
            "page": int(page) if page is not None else (int(m.group(1)) if m else None),
            "chapter": first(r, "chapter", default=""),
            "section_title": first(r, "section_title", "section", "heading", default=""),
            "subsection_title": first(r, "subsection_title", "subsection", default=""),
            "target_text": str(first(r, "target_text", "text", "content", default="")).strip(),
            "is_environmental": bool(to_bool(env)) if env is not None else bool(labels),
            "labels": labels, "labels_standard": sorted({l.split("-")[0] for l in labels}),
            "evidence": ev,
            "previous_text": first(r, "previous_text", default=None),
            "next_text": first(r, "next_text", default=None),
            "content_type": str(first(r, "content_type", default="paragraph")).split(" ")[0],
            "table_part": None,
            "annotations": first(r, "annotations", default=[{"annotator": "A00", "labels": labels}]),
            "annotation_status": first(r, "annotation_status", default="imported_jsonl"),
            "needs_review": bool(first(r, "needs_review", default=False)),
            "is_synthetic": False,
            "source_ref": {"file": Path(path).name, "block_id": sid, "page": page},
            "_order": (int(m.group(1)), int(m.group(2))) if m else (0, len(recs)),
        })
    by_doc = {}
    for r in recs:
        by_doc.setdefault(r["document_id"], []).append(r)
    for rows in by_doc.values():
        rows.sort(key=lambda x: x["_order"])
        for i, r in enumerate(rows):
            if r["previous_text"] is None:
                r["previous_text"] = rows[i - 1]["target_text"] if i > 0 else ""
            if r["next_text"] is None:
                r["next_text"] = rows[i + 1]["target_text"] if i + 1 < len(rows) else ""
    for r in recs:
        r.pop("_order")
    return recs


def validate(records, valid_codes):
    """Kiểm tra theo yêu cầu D2 của giảng viên + mục 9.1, 14."""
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
        if r["content_type"] == "paragraph" and n_sent > 5:  # mục 14: khuyến nghị 1-5 câu
            issues.append({"sample_id": sid, "type": "target_over_5_sentences", "detail": n_sent})
    return issues


def read_excel_dir(folder):
    """Đọc mọi file Excel đã gán nhãn trong một thư mục."""
    records = []
    files = sorted(p for p in Path(folder).glob("*.xlsx") if not p.name.startswith("~$"))
    if not files:
        print(f"⚠ Không có file .xlsx trong {folder}")
    for f in files:
        sheet = pick_sheet(f)
        if not sheet:
            print(f"Bỏ qua {f.name}: chưa có sheet gán nhãn (Blocks, Samples hoặc *_label)")
            continue
        if sheet == "Sentences":
            recs = sentences_to_records(pd.read_excel(f, sheet_name="Sentences"), f.name)
            print(f"Đọc {folder}/{f.name} [Sentences]: {len(recs)} câu đã gán "
                  f"({sum(r['is_environmental'] for r in recs)} môi trường)")
        elif sheet == "Blocks":
            recs = blocks_to_records(pd.read_excel(f, sheet_name="Blocks"), f.name)
            print(f"Đọc {folder}/{f.name} [Blocks]: {len(recs)} block đã gán "
                  f"({sum(r['is_environmental'] for r in recs)} môi trường)")
        else:
            df = pd.read_excel(f, sheet_name=sheet).rename(columns=RENAME)
            recs = [row_to_record(r) for r in df.to_dict("records")]
            print(f"Đọc {folder}/{f.name} [{sheet}]: {len(recs)} sample")
        for r in recs:
            r["source_file"] = f.name
        records += recs
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[], help="mã công ty cho TRAIN")
    ap.add_argument("--val", nargs="*", default=[], help="mã công ty cho VALIDATION")
    ap.add_argument("--test", nargs="*", default=None, help="mã công ty cho TEST (mặc định: còn lại)")
    ap.add_argument("--use-synthetic", action="store_true", help="thêm dữ liệu tăng cường vào TRAIN (mặc định tắt)")
    ap.add_argument("--raw-dir", default=None, help="thư mục chứa Excel đã gán nhãn (mặc định data/raw)")
    ap.add_argument("--test-dir", default=None,
                    help="thư mục Excel dùng làm TEST; khi có, mọi file trong --raw-dir là TRAIN (chia theo thư mục)")
    ap.add_argument("--val-dir", default=None, help="thư mục Excel dùng làm VALIDATION (tùy chọn)")
    ap.add_argument("--jsonl", nargs="*", default=None,
                    help="dùng file JSONL D2 có sẵn thay cho Excel trong data/raw (vd data/d2/*.jsonl)")
    a = ap.parse_args()

    records = []
    for f in a.jsonl or []:
        recs = load_external_jsonl(f)
        records += recs
        print(f"Đọc {f} (JSONL D2 có sẵn): {len(recs)} sample")
    raw_dir = Path(a.raw_dir) if a.raw_dir else RAW
    by_folder = a.test_dir is not None or a.val_dir is not None   # chia theo thư mục thay vì theo mã công ty
    if not a.jsonl:
        for split, d in [("train" if by_folder else None, raw_dir), ("validation", a.val_dir), ("test", a.test_dir)]:
            if d is None:
                continue
            recs = read_excel_dir(Path(d))
            for r in recs:
                r["split"] = split
            records += recs

    synthetic = []
    if a.use_synthetic:
        for f in sorted(SYN_DIR.glob("*.jsonl")):
            synthetic += read_jsonl(f)
        if synthetic:
            print(f"Dữ liệu tăng cường: {len(synthetic)} sample (chỉ vào TRAIN)")

    valid = {c["gri_code"] for c in json.loads(F_STANDARDS.read_text(encoding="utf-8"))}
    issues = validate(records + synthetic, valid)

    # Mục 15: chia theo công ty (mặc định) hoặc theo thư mục (--test-dir), không random theo câu
    companies = sorted({r["company_id"] for r in records})
    if by_folder:
        split_of = {c: "+".join(sorted({r["split"] for r in records if r["company_id"] == c})) for c in companies}
        overlap = sorted(c for c, sp in split_of.items() if "train" in sp and "test" in sp)
        if overlap:
            print(f"⚠ Công ty có ở cả TRAIN và TEST: {overlap}. Kết quả có thể bị thổi phồng do cùng văn phong "
                  f"báo cáo (mục 15); nên ghi rõ điều này khi báo cáo.")
    else:
        test = a.test if a.test is not None else [c for c in companies if c not in a.train + a.val]
        split_of = {**{c: "train" for c in a.train}, **{c: "validation" for c in a.val}, **{c: "test" for c in test}}
        for r in records:
            r["split"] = split_of.get(r["company_id"], "unused")
    dup = [sid for sid, n in Counter(r["sample_id"] for r in records).items() if n > 1]
    if dup:
        print(f"⚠ {len(dup)} sample_id trùng giữa các file (vd {dup[:3]}): kiểm tra file nào bị chép hai lần")
    for r in synthetic:
        r["split"] = "train"
    records += synthetic

    write_jsonl(F_SAMPLES, records)
    for name, path in [("train", F_TRAIN), ("validation", F_VAL), ("test", F_TEST)]:
        write_jsonl(path, [r for r in records if r["split"] == name])

    report = {
        "n_samples": len(records),
        "n_real": len(records) - len(synthetic),
        "n_synthetic": len(synthetic),
        "n_environmental": sum(r["is_environmental"] for r in records),
        "n_with_disclosure": sum(bool(r["labels"]) for r in records),
        "n_multilabel": sum(len(r["labels"]) >= 2 for r in records),
        "n_table": sum(r["content_type"] == "table" for r in records),
        "annotation_status": Counter(r["annotation_status"] for r in records),
        "split": {**{c: split_of.get(c, "unused") for c in companies}, **({"SYN": "train"} if synthetic else {})},
        "split_sizes": Counter(r["split"] for r in records),
        "files_by_split": {sp: sorted({r.get("source_file", "") for r in records if r["split"] == sp})
                           for sp in ["train", "validation", "test"]},
        "label_counts_by_split": {s: Counter(l for r in records if r["split"] == s for l in r["labels"]).most_common()
                                  for s in ["train", "validation", "test"]},
        "issues_by_type": Counter(i["type"] for i in issues),
        "issues": issues,
    }
    write_json(OUT / "d2_validation_report.json", report)
    print(f"{len(records)} sample | split: {dict(report['split_sizes'])} | công ty: {report['split']}")
    print("Lỗi/cảnh báo:", dict(report["issues_by_type"]) or "không có")


if __name__ == "__main__":
    main()

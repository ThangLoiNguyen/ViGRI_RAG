"""Bước 1 - D2: Excel đã gán nhãn -> JSONL chuẩn + kiểm tra + chia tập.

Ứng với các mục: 10 (record), 11 (file), 12 (annotation/adjudication),
13 (bảng), 14 (độ dài target), 15 (split theo công ty), 18 (schema tối thiểu).

Đọc mọi file .xlsx trong data/raw. Với mỗi file, ưu tiên sheet đã gán nhãn:
  "<...>_label" (vd Blocks_label do annotate_ai tạo)  >  "Samples"  >  bỏ qua nếu chưa có nhãn.
Dữ liệu tăng cường (data/synthetic/*.jsonl) luôn được đưa vào TRAIN.

Dùng:
  python -m vigri.d2_dataset                                    # ACG -> test, SYN -> train
  python -m vigri.d2_dataset --train TNG STK --val MSH --test ACG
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


def pick_sheet(path):
    sheets = pd.ExcelFile(path).sheet_names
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
    for col in [c for c in r if re.match(r"AI\d+_.*_labels$", str(c))]:   # gợi ý của AI (annotate_ai)
        annotations.append({"annotator": col[:-7], "labels": parse_disclosures(g(col))})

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[], help="mã công ty cho TRAIN")
    ap.add_argument("--val", nargs="*", default=[], help="mã công ty cho VALIDATION")
    ap.add_argument("--test", nargs="*", default=None, help="mã công ty cho TEST (mặc định: còn lại)")
    ap.add_argument("--no-synthetic", action="store_true", help="không dùng dữ liệu tăng cường")
    ap.add_argument("--jsonl", nargs="*", default=None,
                    help="dùng file JSONL D2 có sẵn thay cho Excel trong data/raw (vd data/d2/*.jsonl)")
    a = ap.parse_args()

    records = []
    for f in a.jsonl or []:
        recs = load_external_jsonl(f)
        records += recs
        print(f"Đọc {f} (JSONL D2 có sẵn): {len(recs)} sample")
    for f in ([] if a.jsonl else sorted(RAW.glob("*.xlsx"))):
        sheet = pick_sheet(f)
        if not sheet:
            print(f"Bỏ qua {f.name}: chưa có sheet gán nhãn (Samples hoặc *_label)")
            continue
        df = pd.read_excel(f, sheet_name=sheet).rename(columns=RENAME)
        records += [row_to_record(r) for r in df.to_dict("records")]
        print(f"Đọc {f.name} [{sheet}]: {len(df)} sample")

    synthetic = []
    if not a.no_synthetic:
        for f in sorted(SYN_DIR.glob("*.jsonl")):
            synthetic += read_jsonl(f)
        if synthetic:
            print(f"Dữ liệu tăng cường: {len(synthetic)} sample (chỉ vào TRAIN)")

    valid = {c["gri_code"] for c in json.loads(F_STANDARDS.read_text(encoding="utf-8"))}
    issues = validate(records + synthetic, valid)

    # Mục 15: chia theo công ty, không random theo câu
    companies = sorted({r["company_id"] for r in records})
    test = a.test if a.test is not None else [c for c in companies if c not in a.train + a.val]
    split_of = {**{c: "train" for c in a.train}, **{c: "validation" for c in a.val}, **{c: "test" for c in test}}
    for r in records:
        r["split"] = split_of.get(r["company_id"], "unused")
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

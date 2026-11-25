"""Tạo hàng đợi kiểm duyệt gold mà không tự động sửa nhãn nguồn.

Mỗi dòng tương ứng một (block, disclosure). Quy tắc chỉ dùng để ưu tiên kiểm duyệt;
`REVIEW_*` không đồng nghĩa nhãn sai. Chuyên gia điền `adjudication` bằng
ACCEPT / REJECT / UNCERTAIN và ghi lý do trước khi dùng làm provenance huấn luyện.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from vigri.common import F_SAMPLES, ROOT, is_substring, read_jsonl, write_jsonl
from vigri.rules import disclosure_requirements_met

DECISIONS = {"", "ACCEPT", "REJECT", "UNCERTAIN"}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_adjudication_manifest(samples_path, queue_path, output_path, queue_rows, applied):
    """Manifest truy vết được; không tự tuyên bố review tự động là human gold."""
    decisions = Counter(str(r.get("adjudication", "")).strip().upper() or "BLANK" for r in queue_rows)
    reviewers = Counter(str(r.get("reviewer", "")).strip() or "UNASSIGNED" for r in queue_rows
                        if str(r.get("adjudication", "")).strip())
    return {
        "schema_version": 1,
        "status": "shadow_candidate_not_independently_signed",
        "production_promoted": False,
        "policy": "reviewer_decisions_only_no_source_overwrite",
        "inputs": {
            "samples": {"path": str(Path(samples_path)), "sha256": sha256_file(samples_path)},
            "adjudication_queue": {"path": str(Path(queue_path)), "sha256": sha256_file(queue_path)},
        },
        "output": {"path": str(Path(output_path)), "sha256": sha256_file(output_path)},
        "decision_counts": dict(decisions),
        "applied_counts": applied,
        "reviewer_counts": dict(reviewers),
        "remaining_uncertain": decisions.get("UNCERTAIN", 0),
        "release_gate": "requires independent human sign-off and non-regression evaluation",
    }


def audit_row(record, code):
    text = record.get("target_text") or ""
    requirement_ok, requirement_reason = disclosure_requirements_met(text, code)
    spans = (record.get("evidence") or {}).get(code, [])
    valid_spans = [s for s in spans if is_substring(s, text)]
    if not requirement_ok:
        status = "REVIEW_RULE_CONFLICT"
    elif spans and len(valid_spans) != len(spans):
        status = "REVIEW_EVIDENCE_INVALID"
    elif not valid_spans:
        status = "REVIEW_EVIDENCE_MISSING"
    else:
        status = "ACCEPT_CANDIDATE"
    return {
        "sample_id": record["sample_id"], "document_id": record["document_id"],
        "company_id": record["company_id"], "page": record.get("page"), "gri_code": code,
        "audit_status": status, "requirement_ok": requirement_ok,
        "requirement_reason": requirement_reason, "evidence_count": len(spans),
        "valid_evidence_count": len(valid_spans),
        "section_title": record.get("section_title", ""),
        "subsection_title": record.get("subsection_title", ""),
        "target_text": text, "previous_text": record.get("previous_text", ""),
        "next_text": record.get("next_text", ""),
        "adjudication": "", "reviewer": "", "review_note": "",
    }


def build_audit_queue(records):
    return [audit_row(record, code) for record in records for code in record.get("labels", [])]


def validate_adjudications(rows):
    invalid = [r for r in rows if str(r.get("adjudication", "")).strip().upper() not in DECISIONS]
    if invalid:
        raise ValueError(f"Có {len(invalid)} quyết định ngoài {sorted(DECISIONS)}")
    missing_reviewer = [r for r in rows if str(r.get("adjudication", "")).strip() and
                        not str(r.get("reviewer", "")).strip()]
    if missing_reviewer:
        raise ValueError(f"Có {len(missing_reviewer)} quyết định thiếu reviewer")


def read_queue(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    validate_adjudications(rows)
    return rows


def apply_adjudications(records, queue_rows):
    """Áp quyết định vào bản sao record; không mutate đầu vào và không tự suy diễn ô trống."""
    decisions = {(r["sample_id"], r["gri_code"]): str(r.get("adjudication", "")).strip().upper()
                 for r in queue_rows if str(r.get("adjudication", "")).strip()}
    output, counts = [], Counter()
    for original in records:
        row = {**original, "labels": list(original.get("labels", [])),
               "label_confidence": dict(original.get("label_confidence") or {}),
               "hard_negative_labels": list(original.get("hard_negative_labels") or [])}
        for code in list(row["labels"]):
            decision = decisions.get((row["sample_id"], code))
            if not decision:
                continue
            counts[decision] += 1
            if decision == "REJECT":
                row["labels"].remove(code)
                row["label_confidence"].pop(code, None)
                if code not in row["hard_negative_labels"]:
                    row["hard_negative_labels"].append(code)
            elif decision == "UNCERTAIN":
                row["label_confidence"][code] = "LOW"
                row["needs_review"] = True
            elif decision == "ACCEPT":
                row["label_confidence"][code] = "HIGH"
        row["labels_standard"] = sorted({c.split("-")[0] for c in row["labels"]})
        output.append(row)
    return output, dict(counts)


def write_queue(rows, csv_path, report_path):
    csv_path, report_path = Path(csv_path), Path(report_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["sample_id", "gri_code", "audit_status", "adjudication"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    counts = Counter(r["audit_status"] for r in rows)
    per_code = {}
    for code in sorted({r["gri_code"] for r in rows}):
        subset = [r for r in rows if r["gri_code"] == code]
        per_code[code] = {"total": len(subset), "statuses": dict(Counter(r["audit_status"] for r in subset))}
    report = {"policy": "audit_only_no_automatic_gold_mutation", "rows": len(rows),
              "status_counts": dict(counts), "per_code": per_code, "queue": str(csv_path)}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="Tạo queue kiểm duyệt gold GRI")
    ap.add_argument("--samples", default=str(F_SAMPLES))
    ap.add_argument("--csv", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_QUEUE.csv"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "gold_audit_report.json"))
    ap.add_argument("--apply", action="store_true", help="áp decision đã có reviewer sang file mới")
    ap.add_argument("--output-samples", default=str(ROOT / "data" / "processed" / "samples_adjudicated.jsonl.gz"))
    ap.add_argument("--manifest", default="", help="manifest provenance; mặc định cạnh output samples")
    args = ap.parse_args()
    if args.apply:
        queue_rows = read_queue(args.csv)  # đọc trước; tuyệt đối không tái tạo/ghi đè queue đã duyệt
        output = Path(args.output_samples)
        if output.resolve() == Path(args.samples).resolve():
            raise SystemExit("Từ chối ghi đè samples nguồn; hãy chọn --output-samples khác")
        adjudicated, applied = apply_adjudications(read_jsonl(args.samples), queue_rows)
        write_jsonl(output, adjudicated)
        manifest_path = Path(args.manifest) if args.manifest else Path(str(output) + ".manifest.json")
        manifest = build_adjudication_manifest(args.samples, args.csv, output, queue_rows, applied)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        report = {"policy": "reviewer_decisions_only", "applied": applied,
                  "output_samples": str(output), "manifest": str(manifest_path)}
    else:
        rows = build_audit_queue(read_jsonl(args.samples))
        report = write_queue(rows, args.csv, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

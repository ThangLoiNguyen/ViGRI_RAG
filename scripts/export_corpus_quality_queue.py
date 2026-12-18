"""Export a read-only adjudication queue for active-corpus quality warnings.

The script never edits source workbooks, canonical labels, or the frozen corpus.
Rows from the held-out test split are explicitly marked inspection-only.
"""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
QA = ROOT / "data" / "qa"
REPORT_PATH = PROC / "data_quality_report.json"
MANIFEST_PATH = PROC / "corpus_manifest.json"
SPLIT_PATH = PROC / "split_manifest.json"
SAMPLES_PATH = PROC / "samples.jsonl.gz"
CSV_PATH = QA / "corpus_quality_adjudication_queue_2026-12-18.csv"
SUMMARY_PATH = QA / "corpus_quality_adjudication_queue_2026-12-18.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    split_manifest = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    sample_hash = manifest.get("artifact", {}).get("sha256")
    if report.get("samples_sha256") != sample_hash:
        raise SystemExit("Quality report and active corpus manifest have different sample hashes")

    records = {}
    with gzip.open(SAMPLES_PATH, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            records[record["sample_id"]] = record

    findings = {}
    for issue in report.get("issues", []):
        if issue.get("type") not in {"target_over_5_sentences", "evidence_not_in_target"}:
            continue
        item = findings.setdefault(issue["sample_id"], {"types": [], "details": []})
        item["types"].append(issue["type"])
        item["details"].append(issue.get("detail"))

    assignments = split_manifest.get("assignment", {})
    rows = []
    for sample_id, finding in sorted(findings.items()):
        record = records[sample_id]
        split = assignments.get(record.get("company_id"), "unknown")
        test_frozen = split == "test"
        has_long_target = "target_over_5_sentences" in finding["types"]
        has_evidence_mismatch = "evidence_not_in_target" in finding["types"]
        has_disclosure_label = bool(record.get("labels"))
        if test_frozen:
            priority = "FROZEN_TEST_INSPECTION_ONLY"
        elif has_evidence_mismatch:
            priority = "P1_EXPERT_CHECK_EVIDENCE_SPAN"
        elif has_long_target and has_disclosure_label:
            priority = "P1_REVIEW_DISCLOSURE_BLOCK_BOUNDARY"
        else:
            priority = "P2_REVIEW_LONG_BLOCK_SEGMENTATION"
        if test_frozen:
            guidance = "Inspect source only; do not use this row to tune model or thresholds."
        elif has_evidence_mismatch:
            guidance = "Compare with the source workbook; correct evidence span only after expert confirmation."
        elif has_disclosure_label:
            guidance = "Check for mixed disclosure topics; split only at source boundaries, then expert-confirm labels."
        else:
            guidance = "Check paragraph integrity and topic mixing; segmentation is advisory, preserve labels absent adjudication."
        rows.append({
            "sample_id": sample_id,
            "company_id": record.get("company_id", ""),
            "document_id": record.get("document_id", ""),
            "split": split,
            "source_file": record.get("source_file", ""),
            "content_type": record.get("content_type", ""),
            "issue_types": "; ".join(sorted(set(finding["types"]))),
            "priority": priority,
            "review_guidance": guidance,
            "issue_details": json.dumps(finding["details"], ensure_ascii=False),
            "labels": "; ".join(record.get("labels") or []),
            "evidence_json": json.dumps(record.get("evidence") or {}, ensure_ascii=False),
            "target_text": record.get("target_text", ""),
            "handling": "FROZEN_TEST_INSPECTION_ONLY" if test_frozen else "EXPERT_ADJUDICATION_REQUIRED",
            "expert_decision": "",
            "expert_notes": "",
        })

    QA.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else [
        "sample_id", "company_id", "document_id", "split", "source_file", "content_type",
        "issue_types", "issue_details", "labels", "evidence_json", "target_text", "handling",
        "priority", "review_guidance", "expert_decision", "expert_notes",
    ]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    issue_counts = Counter(issue_type for row in rows for issue_type in row["issue_types"].split("; "))
    labeled_long = sum(
        "target_over_5_sentences" in row["issue_types"] and bool(row["labels"])
        for row in rows
    )
    summary = {
        "corpus_release_id": report.get("corpus_release_id"),
        "samples_sha256": sample_hash,
        "queue_sha256": sha256(CSV_PATH),
        "queue_rows": len(rows),
        "issue_counts_nonexclusive": dict(sorted(issue_counts.items())),
        "long_targets_with_disclosure_labels": labeled_long,
        "by_split": dict(sorted(Counter(row["split"] for row in rows).items())),
        "by_priority": dict(sorted(Counter(row["priority"] for row in rows).items())),
        "test_rows_inspection_only": sum(row["handling"] == "FROZEN_TEST_INSPECTION_ONLY" for row in rows),
        "source_labels_modified": False,
        "source_corpus_modified": False,
        "csv_path": str(CSV_PATH.relative_to(ROOT)),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

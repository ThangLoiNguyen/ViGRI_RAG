"""Recompute the data-quality report from the active frozen corpus artifact."""
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vigri.common import (F_DATA_QUALITY_REPORT, F_SAMPLES, F_STANDARDS, PROC,
                          load_standards, read_jsonl)
from vigri.d2_dataset import validate


def main():
    records = read_jsonl(F_SAMPLES)
    release = json.loads((PROC / "corpus_release.json").read_text(encoding="utf-8"))
    manifest = json.loads((PROC / "corpus_manifest.json").read_text(encoding="utf-8"))
    standards = load_standards()
    valid_codes = {item["gri_code"] for item in standards}
    issues = validate(records, valid_codes)
    label_counts = Counter(code for row in records for code in row["labels"])
    confidence_counts = Counter(
        str(level).upper()
        for row in records
        for level in (row.get("label_confidence") or {}).values()
    )
    quality = {
        "corpus_release_id": release.get("release_id"),
        "samples_sha256": manifest.get("artifact", {}).get("sha256"),
        "taxonomy_sha256": manifest.get("taxonomy", {}).get("sha256"),
        "canonical_library_sha256": manifest.get("taxonomy", {}).get("canonical_library_sha256"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "records": len(records),
        "source_files_with_records": len({row.get("source_file") for row in records}),
        "documents": len({row["document_id"] for row in records}),
        "companies": len({row["company_id"] for row in records}),
        "environmental": sum(bool(row["is_environmental"]) for row in records),
        "disclosure_records": sum(bool(row["labels"]) for row in records),
        "label_occurrences": sum(len(row["labels"]) for row in records),
        "needs_review": sum(bool(row.get("needs_review")) for row in records),
        "confidence_occurrences": dict(confidence_counts),
        "label_counts": dict(sorted(label_counts.items())),
        "issue_counts": dict(Counter(issue["type"] for issue in issues)),
        "issues": issues,
    }
    F_DATA_QUALITY_REPORT.write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in quality.items() if key != "issues"},
                     ensure_ascii=False, indent=2))
    print(f"Report: {F_DATA_QUALITY_REPORT}")


if __name__ == "__main__":
    main()

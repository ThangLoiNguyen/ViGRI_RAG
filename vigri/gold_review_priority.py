"""Tạo worklist ưu tiên Gold Audit mà không quyết định thay người duyệt.

Script chỉ sắp xếp các dòng hiện có dựa trên lỗi evidence/rule, metric held-out,
support và nhóm nội dung lặp. Nó không sửa ``adjudication`` và không tạo
hard-negative.
"""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from vigri.common import ROOT
from vigri.gold_audit import read_queue


STATUS_WEIGHT = {
    "REVIEW_EVIDENCE_INVALID": 100.0,
    "REVIEW_EVIDENCE_MISSING": 95.0,
    "REVIEW_RULE_CONFLICT": 65.0,
    "ACCEPT_CANDIDATE": 10.0,
}


def normalized_target(text):
    text = unicodedata.normalize("NFC", str(text or "")).lower()
    return re.sub(r"\s+", " ", text).strip()


def duplicate_key(row):
    raw = f"{row.get('gri_code', '')}\n{normalized_target(row.get('target_text'))}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def metric_maps(baseline, taxonomy):
    per_label = (baseline.get("test", {}).get("multilabel_on_true_environmental", {})
                 .get("per_label", {}))
    labels = taxonomy.get("labels", {})
    return ({code: float(values.get("f1", 0.0)) for code, values in per_label.items()},
            {code: int(values.get("total_occurrences", 0)) for code, values in labels.items()})


def prioritize(rows, baseline, taxonomy):
    f1_by_code, support_by_code = metric_maps(baseline, taxonomy)
    group_sizes = Counter(duplicate_key(row) for row in rows)
    seen_groups, output = set(), []
    for row in rows:
        code = row.get("gri_code", "")
        status = row.get("audit_status", "")
        f1 = f1_by_code.get(code, 0.0)
        support = support_by_code.get(code, 0)
        score = STATUS_WEIGHT.get(status, 40.0) + 30.0 * (1.0 - f1)
        factors = [status or "UNKNOWN_STATUS", f"heldout_f1={f1:.3f}"]
        if support == 0:
            score += 30.0; factors.append("zero_positive_support")
        elif support < 20:
            score += 20.0; factors.append("very_low_support")
        elif support < 50:
            score += 10.0; factors.append("low_support")
        if str(row.get("requirement_ok", "")).strip().upper() == "FALSE":
            score += 10.0; factors.append("requirement_failed")
        if int(row.get("valid_evidence_count") or 0) == 0:
            score += 10.0; factors.append("no_valid_evidence")
        key = duplicate_key(row)
        representative = key not in seen_groups
        seen_groups.add(key)
        band = "CRITICAL" if score >= 120 else "HIGH" if score >= 90 else "MEDIUM" if score >= 60 else "LOW"
        output.append({**row,
                       "priority_score": f"{score:.2f}", "priority_band": band,
                       "priority_factors": "; ".join(factors),
                       "heldout_f1": f"{f1:.6f}", "corpus_label_support": support,
                       "duplicate_group_id": key, "duplicate_group_size": group_sizes[key],
                       "duplicate_representative": "TRUE" if representative else "FALSE"})
    return sorted(output, key=lambda row: (-float(row["priority_score"]),
                                           row["duplicate_representative"] != "TRUE",
                                           row.get("gri_code", ""), row.get("sample_id", "")))


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def summarize(rows, output_path):
    per_code = defaultdict(Counter)
    for row in rows:
        per_code[row["gri_code"]][row["priority_band"]] += 1
    representatives = sum(row["duplicate_representative"] == "TRUE" for row in rows)
    return {
        "policy": "priority_only_no_adjudication_no_hard_negative_creation",
        "rows": len(rows),
        "priority_bands": dict(Counter(row["priority_band"] for row in rows)),
        "unique_code_target_groups": representatives,
        "duplicate_rows_avoidable_after_representative_review": len(rows) - representatives,
        "adjudication_counts_unchanged": dict(Counter(row.get("adjudication") or "BLANK" for row in rows)),
        "per_code_priority": {code: dict(counts) for code, counts in sorted(per_code.items())},
        "output": str(Path(output_path).resolve()),
    }


def main():
    parser = argparse.ArgumentParser(description="Sắp xếp Gold Audit theo rủi ro, không tự adjudicate")
    parser.add_argument("--queue", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_QUEUE.csv"))
    parser.add_argument("--baseline", default=str(ROOT / "reports" / "baseline_report.json"))
    parser.add_argument("--taxonomy", default=str(ROOT / "reports" / "taxonomy_audit.json"))
    parser.add_argument("--output", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_PRIORITY.csv"))
    parser.add_argument("--report", default=str(ROOT / "reports" / "gold_review_priority_report.json"))
    args = parser.parse_args()
    rows = read_queue(args.queue)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    taxonomy = json.loads(Path(args.taxonomy).read_text(encoding="utf-8"))
    prioritized = prioritize(rows, baseline, taxonomy)
    write_csv(args.output, prioritized)
    report = summarize(prioritized, args.output)
    report_path = Path(args.report); report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

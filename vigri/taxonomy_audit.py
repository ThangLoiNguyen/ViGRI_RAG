"""Audit taxonomy GRI và mức hỗ trợ dữ liệu mà không tạo thêm sample.

Artifact này tách bạch ba khái niệm dễ bị nhầm:
  1. nhãn có trong Knowledge Base (LLM/retriever có thể zero-shot),
  2. nhãn có positive trong toàn corpus,
  3. nhãn có positive trong train (baseline có thể học).

Mọi số đếm đều được suy ra từ JSONL hiện có; không sinh, nhân bản hay
nội suy nhãn cho bất kỳ block nào.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from vigri.common import (F_CALIBRATION, F_CONTRASTS, F_GRI_LIBRARY, F_SAMPLES, F_STANDARDS, F_TAXONOMY_AUDIT, F_TEST,
                          F_TRAIN, F_VALIDATION, load_standards, read_jsonl)

REQUIRED_FIELDS = {"gri_code", "standard", "version", "topic", "title_en", "title_vi",
                   "description", "reporting_requirements", "inclusion_cues", "exclusion_notes"}
CODE_RE = re.compile(r"^GRI 30[1-8]-\d+$")
SPLIT_PATHS = {"train": F_TRAIN, "validation": F_VALIDATION,
               "calibration": F_CALIBRATION, "test": F_TEST}


def support_tier(n):
    """Mức hỗ trợ thực nghiệm; là cảnh báo, không phải cách tạo data."""
    if n == 0:
        return "zero_shot_only"
    if n < 10:
        return "very_rare"
    if n < 30:
        return "limited"
    if n < 50:
        return "minimum_practical"
    return "supported"


def _record_stats(records):
    counts = Counter(code for row in records for code in row.get("labels", []))
    companies, documents = defaultdict(set), defaultdict(set)
    confidence = defaultdict(Counter)
    for row in records:
        for code in row.get("labels", []):
            companies[code].add(row.get("company_id"))
            documents[code].add(row.get("document_id"))
            level = (row.get("label_confidence") or {}).get(code, "UNSPECIFIED")
            confidence[code][str(level).upper()] += 1
    return counts, companies, documents, confidence


def audit(standards, corpus, splits, contrasts=None):
    issues = []
    codes = [s.get("gri_code") for s in standards]
    duplicates = sorted(code for code, n in Counter(codes).items() if n > 1)
    if duplicates:
        issues.append({"severity": "error", "type": "duplicate_kb_code", "codes": duplicates})

    for i, item in enumerate(standards):
        missing = sorted(REQUIRED_FIELDS - set(item))
        if missing:
            issues.append({"severity": "error", "type": "missing_kb_fields", "index": i,
                           "code": item.get("gri_code"), "fields": missing})
        code = item.get("gri_code", "")
        if not CODE_RE.fullmatch(code):
            issues.append({"severity": "error", "type": "invalid_kb_code", "code": code})
        elif item.get("standard") != code.split("-")[0]:
            issues.append({"severity": "error", "type": "standard_code_mismatch", "code": code,
                           "standard": item.get("standard")})

    kb_codes = set(codes)
    contrast_keys = []
    for index, edge in enumerate(contrasts or []):
        pair = edge.get("codes", [])
        if len(pair) != 2 or pair[0] == pair[1] or not edge.get("distinction"):
            issues.append({"severity": "error", "type": "invalid_contrast_edge", "index": index})
            continue
        unknown_pair = sorted(set(pair) - kb_codes)
        if unknown_pair:
            issues.append({"severity": "error", "type": "contrast_code_missing_from_kb",
                           "index": index, "codes": unknown_pair})
        key = tuple(sorted(pair))
        if key in contrast_keys:
            issues.append({"severity": "error", "type": "duplicate_contrast_edge",
                           "index": index, "codes": list(key)})
        contrast_keys.append(key)
    observed = {code for row in corpus for code in row.get("labels", [])}
    unknown = sorted(observed - kb_codes)
    if unknown:
        issues.append({"severity": "error", "type": "labels_missing_from_kb", "codes": unknown})

    total, companies, documents, confidence = _record_stats(corpus)
    split_counts = {name: Counter(code for row in rows for code in row.get("labels", []))
                    for name, rows in splits.items()}
    labels = {}
    for item in standards:
        code = item["gri_code"]
        n = total[code]
        train_n = split_counts.get("train", Counter())[code]
        labels[code] = {
            "standard": item["standard"], "version": item["version"],
            "title_en": item["title_en"], "title_vi": item["title_vi"],
            "total_occurrences": n,
            "companies": len(companies[code] - {None}),
            "documents": len(documents[code] - {None}),
            "confidence": dict(sorted(confidence[code].items())),
            "split_occurrences": {name: split_counts.get(name, Counter())[code] for name in SPLIT_PATHS},
            "support_tier": support_tier(n),
            "baseline_mode": "supervised" if train_n >= 2 else "not_trainable_from_current_train",
            "rag_mode": "few_shot" if train_n else "normative_zero_shot",
            "has_validation_support": split_counts.get("validation", Counter())[code] > 0,
            "has_test_support": split_counts.get("test", Counter())[code] > 0,
        }

    zero = [code for code in codes if total[code] == 0]
    not_trainable = [code for code in codes if split_counts.get("train", Counter())[code] < 2]
    missing_val = [code for code in codes if split_counts.get("validation", Counter())[code] == 0]
    missing_test = [code for code in codes if split_counts.get("test", Counter())[code] == 0]
    if zero:
        issues.append({"severity": "warning", "type": "zero_positive_labels", "codes": zero,
                       "effect": "Chỉ có thể zero-shot qua thẻ chuẩn; không có supervised/few-shot evidence."})
    if "GRI 307-1" in zero:
        issues.append({"severity": "warning", "type": "taxonomy_owner_decision_required",
                       "codes": ["GRI 307-1"],
                       "effect": "Mã có trong KB nhưng không xuất hiện trong corpus; giữ zero-shot và bắt buộc human review."})

    return {
        "protocol": {
            "data_policy": "existing_data_only_no_synthetic_samples",
            "corpus_release_id": (json.loads((F_SAMPLES.parent / "corpus_manifest.json").read_text(encoding="utf-8"))
                                  .get("release_id") if (F_SAMPLES.parent / "corpus_manifest.json").exists() else None),
            "taxonomy_source": str(F_STANDARDS),
            "canonical_library_source": str(F_GRI_LIBRARY),
            "canonical_library_sha256": hashlib.sha256(F_GRI_LIBRARY.read_bytes()).hexdigest(),
            "corpus_source": str(F_SAMPLES),
            "split_sources": {k: str(v) for k, v in SPLIT_PATHS.items()},
        },
        "summary": {
            "kb_labels": len(kb_codes), "observed_labels": len(observed),
            "contrast_pairs": len(contrasts or []),
            "zero_positive_labels": len(zero), "baseline_not_trainable_labels": len(not_trainable),
            "labels_without_validation_support": len(missing_val),
            "labels_without_test_support": len(missing_test),
            "unknown_observed_labels": unknown,
        },
        "water_taxonomy_profile": {
            "version": "GRI 303: Water and Effluents 2018",
            "mapping": {
                "GRI 303-1": "Interactions with water as a shared resource",
                "GRI 303-2": "Management of water discharge-related impacts",
                "GRI 303-3": "Water withdrawal",
                "GRI 303-4": "Water discharge",
                "GRI 303-5": "Water consumption",
            },
        },
        "lists": {"zero_positive": zero, "not_trainable_from_train": not_trainable,
                  "missing_validation_support": missing_val, "missing_test_support": missing_test},
        "issues": issues,
        "labels": labels,
    }


def main():
    ap = argparse.ArgumentParser(description="Audit taxonomy, support và coverage từ data hiện có")
    ap.add_argument("--out", default=str(F_TAXONOMY_AUDIT))
    ap.add_argument("--strict", action="store_true", help="trả mã lỗi nếu có taxonomy/schema error")
    args = ap.parse_args()
    standards = load_standards()
    contrasts = json.loads(F_CONTRASTS.read_text(encoding="utf-8")) if F_CONTRASTS.exists() else []
    report = audit(standards, read_jsonl(F_SAMPLES),
                   {name: read_jsonl(path) for name, path in SPLIT_PATHS.items()}, contrasts)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "lists": report["lists"],
                      "issues": report["issues"]}, ensure_ascii=False, indent=2))
    print("Report:", dst)
    if args.strict and any(i["severity"] == "error" for i in report["issues"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

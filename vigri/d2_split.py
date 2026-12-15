"""Chia dataset theo group doanh nghiệp và ghi train/validation/test không rò rỉ.

Không chia ngẫu nhiên theo block: các báo cáo cùng doanh nghiệp thường lặp lại câu
qua nhiều năm. Random search có seed chọn phương án gần tỷ lệ mục tiêu và cân
bằng phân bố multi-label. Manifest lưu group, document và thống kê để tái lập.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from vigri.common import (F_SAMPLES, F_SPLIT_MANIFEST, F_TEST, F_TRAIN, F_VALIDATION,
                          read_jsonl, write_jsonl, assert_no_external_holdout_records)

SPLITS = ("train", "validation", "calibration", "test")
DEFAULT_RATIOS = {"train": 0.60, "validation": 0.15, "calibration": 0.10, "test": 0.15}


def _group_stats(records, group_key):
    groups = defaultdict(list)
    for r in records:
        groups[str(r[group_key])].append(r)
    out = {}
    for group, rows in groups.items():
        out[group] = {
            "records": len(rows),
            "environmental": sum(bool(r["is_environmental"]) for r in rows),
            "labels": Counter(l for r in rows for l in r["labels"]),
            "documents": {r["document_id"] for r in rows},
        }
    return out


def _score_assignment(assignment, stats, ratios):
    total_records = sum(s["records"] for s in stats.values()) or 1
    total_env = sum(s["environmental"] for s in stats.values()) or 1
    total_labels = Counter()
    label_groups = defaultdict(set)
    for group, s in stats.items():
        total_labels.update(s["labels"])
        for label in s["labels"]:
            label_groups[label].add(group)

    actual = {split: {"records": 0, "environmental": 0, "labels": Counter()} for split in SPLITS}
    for group, split in assignment.items():
        s = stats[group]
        actual[split]["records"] += s["records"]
        actual[split]["environmental"] += s["environmental"]
        actual[split]["labels"].update(s["labels"])

    score = 0.0
    for split in SPLITS:
        target = ratios[split]
        score += 8 * abs(actual[split]["records"] / total_records - target)
        score += 5 * abs(actual[split]["environmental"] / total_env - target)
        for label, total in total_labels.items():
            score += abs(actual[split]["labels"][label] / total - target) / max(len(total_labels), 1)

    # Train phải chứa mọi nhãn. Validation/test nên chứa nhãn xuất hiện ở >=3 group.
    # Calibration cần cả positive/negative nhưng không bị ép chứa mọi nhãn hiếm: các mã hiếm
    # sẽ dùng calibrator cấp nhánh hoặc giữ nguyên score.
    for label, groups in label_groups.items():
        if actual["train"]["labels"][label] < min(2, total_labels[label]):
            score += 1000
        if len(groups) >= 3:
            score += 30 * (not actual["validation"]["labels"][label])
            score += 30 * (not actual["test"]["labels"][label])
    return score


def split_records(records, group_key="company_id", seed=42, ratios=None, trials=5000, fixed_assignment=None):
    """Trả (rows_by_split, assignment); các group tuyệt đối không giao nhau."""
    ratios = ratios or DEFAULT_RATIOS
    if set(ratios) != set(SPLITS) or abs(sum(ratios.values()) - 1) > 1e-9:
        raise ValueError("ratios phải gồm train/validation/calibration/test và có tổng bằng 1")
    stats = _group_stats(records, group_key)
    groups = sorted(stats)
    if len(groups) < len(SPLITS):
        raise ValueError("Cần ít nhất 4 group để chia train/validation/calibration/test")

    counts = {name: max(1, round(len(groups) * ratios[name]))
              for name in ("validation", "calibration", "test")}
    counts["train"] = len(groups) - sum(counts.values())
    if counts["train"] < 1:
        raise ValueError("Tỷ lệ không để lại group cho train")

    fixed_assignment = {str(k): str(v) for k, v in (fixed_assignment or {}).items()}
    unknown = set(fixed_assignment) - set(groups)
    invalid = {v for v in fixed_assignment.values() if v not in SPLITS}
    if unknown or invalid:
        raise ValueError(f"Anchor split không hợp lệ: unknown={sorted(unknown)}, split={sorted(invalid)}")
    fixed_counts = Counter(fixed_assignment.values())
    slots = {split: counts[split] - fixed_counts[split] for split in SPLITS}
    if any(n < 0 for n in slots.values()) or sum(slots.values()) != len(groups) - len(fixed_assignment):
        raise ValueError(f"Anchor vượt số group mục tiêu: counts={counts}, fixed={dict(fixed_counts)}")
    free_groups = [g for g in groups if g not in fixed_assignment]

    rng = random.Random(seed)
    best_score, best = float("inf"), None
    for _ in range(max(1, trials)):
        order = free_groups[:]
        rng.shuffle(order)
        assignment = dict(fixed_assignment)
        p = 0
        for split in ("test", "calibration", "validation", "train"):
            for group in order[p:p + slots[split]]:
                assignment[group] = split
            p += slots[split]
        score = _score_assignment(assignment, stats, ratios)
        if score < best_score:
            best_score, best = score, assignment

    rows = {split: [] for split in SPLITS}
    for r in records:
        item = {**r, "split": best[str(r[group_key])]}
        rows[item["split"]].append(item)
    return rows, best


def summarize(rows):
    labels = Counter(l for r in rows for l in r["labels"])
    return {
        "records": len(rows),
        "documents": len({r["document_id"] for r in rows}),
        "companies": len({r["company_id"] for r in rows}),
        "environmental": sum(bool(r["is_environmental"]) for r in rows),
        "disclosure_records": sum(bool(r["labels"]) for r in rows),
        "label_occurrences": sum(labels.values()),
        "labels": dict(sorted(labels.items())),
        "needs_review": sum(bool(r.get("needs_review")) for r in rows),
    }


def write_splits(records, group_key="company_id", seed=42, trials=5000, fixed_assignment=None):
    assert_no_external_holdout_records(records, "split input")
    rows, assignment = split_records(records, group_key, seed, trials=trials,
                                     fixed_assignment=fixed_assignment)
    from vigri.common import F_CALIBRATION
    paths = {"train": F_TRAIN, "validation": F_VALIDATION,
             "calibration": F_CALIBRATION, "test": F_TEST}
    for split, path in paths.items():
        write_jsonl(path, rows[split])
    manifest = {
        "version": 2,
        "corpus_release_id": (json.loads((F_SAMPLES.parent / "corpus_manifest.json").read_text(encoding="utf-8"))
                              .get("release_id") if (F_SAMPLES.parent / "corpus_manifest.json").exists() else None),
        "seed": seed,
        "group_key": group_key,
        "fixed_assignment": dict(sorted((fixed_assignment or {}).items())),
        "ratios": dict(DEFAULT_RATIOS),
        "assignment": dict(sorted(assignment.items())),
        "summary": {split: summarize(rows[split]) for split in SPLITS},
    }
    F_SPLIT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Chia samples theo doanh nghiệp, chống rò rỉ giữa train/val/test")
    ap.add_argument("--group-key", default="company_id", choices=("company_id", "document_id"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--anchor", help="JSON map company -> split cần giữ cố định")
    a = ap.parse_args()
    fixed = json.loads(Path(a.anchor).read_text(encoding="utf-8")) if a.anchor else None
    manifest = write_splits(read_jsonl(F_SAMPLES), a.group_key, a.seed, a.trials, fixed)
    for split in SPLITS:
        print(split, manifest["summary"][split])
    print("Manifest:", F_SPLIT_MANIFEST)


if __name__ == "__main__":
    main()

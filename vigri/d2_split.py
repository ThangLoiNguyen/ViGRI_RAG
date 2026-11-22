"""Chia dataset theo group doanh nghiệp và ghi train/validation/test không rò rỉ.

Không chia ngẫu nhiên theo block: các báo cáo cùng doanh nghiệp thường lặp lại câu
qua nhiều năm. Random search có seed chọn phương án gần tỷ lệ mục tiêu và cân
bằng phân bố multi-label. Manifest lưu group, document và thống kê để tái lập.
"""
import argparse
import json
import random
from collections import Counter, defaultdict

from vigri.common import (F_SAMPLES, F_SPLIT_MANIFEST, F_TEST, F_TRAIN, F_VALIDATION,
                          read_jsonl, write_jsonl)

SPLITS = ("train", "validation", "test")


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

    # Train phải chứa mọi nhãn. Val/test nên chứa nhãn xuất hiện ở >=3 group.
    for label, groups in label_groups.items():
        if actual["train"]["labels"][label] < min(2, total_labels[label]):
            score += 1000
        if len(groups) >= 3:
            score += 30 * (not actual["validation"]["labels"][label])
            score += 30 * (not actual["test"]["labels"][label])
    return score


def split_records(records, group_key="company_id", seed=42, ratios=None, trials=5000):
    """Trả (rows_by_split, assignment); các group tuyệt đối không giao nhau."""
    ratios = ratios or {"train": 0.70, "validation": 0.15, "test": 0.15}
    if set(ratios) != set(SPLITS) or abs(sum(ratios.values()) - 1) > 1e-9:
        raise ValueError("ratios phải gồm train/validation/test và có tổng bằng 1")
    stats = _group_stats(records, group_key)
    groups = sorted(stats)
    if len(groups) < 3:
        raise ValueError("Cần ít nhất 3 group để chia train/validation/test")

    counts = {"validation": max(1, round(len(groups) * ratios["validation"])),
              "test": max(1, round(len(groups) * ratios["test"]))}
    counts["train"] = len(groups) - counts["validation"] - counts["test"]
    if counts["train"] < 1:
        raise ValueError("Tỷ lệ không để lại group cho train")

    rng = random.Random(seed)
    best_score, best = float("inf"), None
    for _ in range(max(1, trials)):
        order = groups[:]
        rng.shuffle(order)
        assignment = {}
        p = 0
        for split in ("test", "validation", "train"):
            for group in order[p:p + counts[split]]:
                assignment[group] = split
            p += counts[split]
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


def write_splits(records, group_key="company_id", seed=42, trials=5000):
    rows, assignment = split_records(records, group_key, seed, trials=trials)
    paths = {"train": F_TRAIN, "validation": F_VALIDATION, "test": F_TEST}
    for split, path in paths.items():
        write_jsonl(path, rows[split])
    manifest = {
        "version": 1,
        "seed": seed,
        "group_key": group_key,
        "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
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
    a = ap.parse_args()
    manifest = write_splits(read_jsonl(F_SAMPLES), a.group_key, a.seed, a.trials)
    for split in SPLITS:
        print(split, manifest["summary"][split])
    print("Manifest:", F_SPLIT_MANIFEST)


if __name__ == "__main__":
    main()

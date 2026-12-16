"""Luồng chuẩn bị dữ liệu duy nhất: 110 workbook -> corpus -> bốn split."""
import json

from vigri.common import F_SAMPLES, PROC, read_jsonl
from vigri.d2_dataset import build_dataset
from vigri.d2_split import SPLITS, write_splits


def main():
    build_dataset()
    anchor_path = PROC / "evaluation_anchor.json"
    fixed_assignment = json.loads(anchor_path.read_text(encoding="utf-8"))
    manifest = write_splits(read_jsonl(F_SAMPLES), group_key="company_id", seed=42,
                            trials=10000, fixed_assignment=fixed_assignment)
    for split in SPLITS:
        print(split, manifest["summary"][split])
    print("Split manifest:", PROC / "split_manifest.json")


if __name__ == "__main__":
    main()

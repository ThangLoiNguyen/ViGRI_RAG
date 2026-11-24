"""Hợp nhất thư viện nhãn Excel do nhóm cung cấp vào taxonomy JSON của app.

Giữ nguyên cue/yêu cầu chi tiết hiện có; cập nhật mô tả, phiên bản, tên tiếng Anh
và bổ sung lưu ý chống gán nhầm + URL cho các mã có trong workbook.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from vigri.common import F_STANDARDS


def sync(library_path, output_path=F_STANDARDS):
    library_path, output_path = Path(library_path), Path(output_path)
    taxonomy = json.loads(output_path.read_text(encoding="utf-8"))
    by_code = {row["gri_code"]: row for row in taxonomy}
    frames = [pd.read_excel(library_path, sheet_name=name) for name in ("Thu_vien_19_ma", "Bo_sung_5_ma")]
    merged = pd.concat(frames, ignore_index=True)
    updated = []
    for values in merged.itertuples(index=False, name=None):
        code, version, title_en, description_vi, anti_confusion, source_url = values[:6]
        code = str(code).strip()
        if code not in by_code:
            raise ValueError(f"Mã {code} có trong thư viện nhưng chưa có trong taxonomy JSON")
        row = by_code[code]
        row["version"] = str(version).strip()
        row["title_en"] = str(title_en).strip()
        row["description"] = str(description_vi).strip()
        note = str(anti_confusion).strip()
        if note and note.lower() != "nan" and note not in row["exclusion_notes"]:
            row["exclusion_notes"].append(note)
        row["library_source_url"] = str(source_url).strip()
        row["library_source_file"] = library_path.name
        updated.append(code)
    output_path.write_text(json.dumps(taxonomy, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return updated


def main():
    ap = argparse.ArgumentParser(description="Đồng bộ workbook thư viện nhãn vào kb/gri_env_standards.json")
    ap.add_argument("library", nargs="?", default="kb/Thu_vien_nhan_GRI_ViGRI_RAG.xlsx")
    ap.add_argument("--output", default=str(F_STANDARDS))
    args = ap.parse_args()
    updated = sync(args.library, args.output)
    print(f"Đã cập nhật {len(updated)} mã: {', '.join(updated)}")


if __name__ == "__main__":
    main()

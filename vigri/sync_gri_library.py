"""Hợp nhất thư viện Excel và khóa taxonomy runtime đang được dự án sử dụng.

`gri_all_standards.json` giữ taxonomy tham khảo đầy đủ. `gri_env_standards.json`
chỉ chứa các mã có trong workbook và là label space duy nhất của runtime.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from vigri.common import F_ALL_STANDARDS, F_STANDARDS


def sync(library_path, output_path=F_STANDARDS, reference_path=F_ALL_STANDARDS):
    library_path, output_path, reference_path = map(Path, (library_path, output_path, reference_path))
    source = reference_path if reference_path.exists() else output_path
    taxonomy = json.loads(source.read_text(encoding="utf-8"))
    by_code = {row["gri_code"]: row for row in taxonomy}
    xls = pd.ExcelFile(library_path)
    main_sheets = [name for name in xls.sheet_names if name.startswith("Thu_vien_")]
    supplemental_sheets = [name for name in xls.sheet_names if name.startswith("Bo_sung_")]
    if not main_sheets or not supplemental_sheets:
        raise ValueError("Workbook cần ít nhất một sheet Thu_vien_* và một sheet Bo_sung_*")
    frames = [pd.read_excel(library_path, sheet_name=name)
              for name in (*main_sheets, *supplemental_sheets)]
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
    if not updated or len(updated) != len(set(updated)):
        raise ValueError(f"Profile ViGRI cần có mã duy nhất, nhận được {len(set(updated))} mã từ {len(updated)} dòng")
    runtime = [by_code[code] for code in updated]
    reference_path.write_text(json.dumps(taxonomy, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    output_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return updated


def main():
    ap = argparse.ArgumentParser(description="Đồng bộ workbook thư viện nhãn vào kb/gri_env_standards.json")
    ap.add_argument("library", nargs="?", default="kb/Thu_vien_nhan_GRI_ViGRI_RAG.xlsx")
    ap.add_argument("--output", default=str(F_STANDARDS))
    ap.add_argument("--reference", default=str(F_ALL_STANDARDS))
    args = ap.parse_args()
    updated = sync(args.library, args.output, args.reference)
    print(f"Đã khóa runtime {len(updated)} mã: {', '.join(updated)}")


if __name__ == "__main__":
    main()

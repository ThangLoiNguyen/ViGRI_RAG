"""Build the runtime GRI taxonomy from the canonical 32-code workbook."""
import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

from openpyxl import load_workbook

from vigri.common import F_GRI_LIBRARY, F_STANDARDS


def _text(value):
    return str(value).strip() if value is not None else ""


def read_library(library_path):
    workbook = load_workbook(library_path, data_only=True, read_only=True)
    sheet_name = "Thu_vien_32_ma"
    if sheet_name not in workbook.sheetnames:
        raise ValueError(f"Workbook thiếu sheet bắt buộc: {sheet_name}")
    rows = workbook[sheet_name].iter_rows(values_only=True)
    headers = [_text(value) for value in next(rows)]
    required = ["Mã GRI", "Phiên bản tiêu chuẩn", "Tên disclosure (EN)",
                "Mô tả tiếng Việt đã chuẩn hóa", "Lưu ý chống gán nhầm",
                "Nguồn tham khảo (URL)", "Trạng thái hiệu lực"]
    missing = sorted(set(required) - set(headers))
    if missing:
        raise ValueError(f"Workbook thiếu cột: {missing}")
    positions = {name: headers.index(name) for name in required}
    entries = []
    for row_number, values in enumerate(rows, start=2):
        if not values or not any(value is not None for value in values):
            continue
        entry = {name: _text(values[index]) if index < len(values) else ""
                 for name, index in positions.items()}
        code = entry["Mã GRI"]
        if not re.fullmatch(r"GRI 30[1-8]-\d+", code):
            raise ValueError(f"Mã GRI không hợp lệ tại dòng {row_number}: {code!r}")
        for name in required[1:]:
            if not entry[name]:
                raise ValueError(f"Ô trống tại dòng {row_number}, cột {name}")
        entries.append(entry)
    codes = [entry["Mã GRI"] for entry in entries]
    if len(entries) != 32 or len(codes) != len(set(codes)):
        raise ValueError(f"Thư viện cần đúng 32 mã duy nhất; nhận {len(entries)} dòng, {len(set(codes))} mã")
    return entries


def _runtime_record(entry, previous, library_sha256, library_path):
    code = entry["Mã GRI"]
    version = entry["Phiên bản tiêu chuẩn"]
    standard = code.split("-")[0]
    topic = version.split(":", 1)[-1].strip()
    # Keep the reviewed operational cues for existing labels. For newly added
    # labels, the library description is the only normative guidance available.
    record = copy.deepcopy(previous) if previous else {
        "gri_code": code,
        "standard": standard,
        "version": version,
        "topic": topic,
        "title_en": entry["Tên disclosure (EN)"],
        "title_vi": entry["Mô tả tiếng Việt đã chuẩn hóa"],
        "description": entry["Mô tả tiếng Việt đã chuẩn hóa"],
        "reporting_requirements": [],
        "inclusion_cues": [entry["Tên disclosure (EN)"], entry["Mô tả tiếng Việt đã chuẩn hóa"].split(";")[0]],
        "exclusion_notes": [],
    }
    record.update({
        "gri_code": code,
        "standard": standard,
        "version": version,
        "topic": topic,
        "title_en": entry["Tên disclosure (EN)"],
        "description": entry["Mô tả tiếng Việt đã chuẩn hóa"],
        "library_anti_confusion_note": entry["Lưu ý chống gán nhầm"],
        "library_source_url": entry["Nguồn tham khảo (URL)"],
        "library_status": entry["Trạng thái hiệu lực"],
        "guidance_scope": "library_summary_not_full_standard" if not previous else previous.get("guidance_scope"),
        "library_source_file": Path(library_path).name,
        "library_sha256": library_sha256,
    })
    note = entry["Lưu ý chống gán nhầm"]
    exclusions = list(record.get("exclusion_notes") or [])
    if note and note not in exclusions:
        exclusions.append(note)
    record["exclusion_notes"] = exclusions
    return record


def sync(library_path=F_GRI_LIBRARY, output_path=F_STANDARDS):
    library_path, output_path = map(Path, (library_path, output_path))
    entries = read_library(library_path)
    digest = hashlib.sha256(library_path.read_bytes()).hexdigest()
    # Keep reviewed enrichment from the existing runtime taxonomy as the workbook
    # is synchronized; the workbook remains authoritative for code and metadata.
    previous_rows = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else []
    previous_by_code = {row["gri_code"]: row for row in previous_rows}
    runtime = [_runtime_record(entry, previous_by_code.get(entry["Mã GRI"]), digest, library_path)
               for entry in entries]
    serialized = json.dumps(runtime, ensure_ascii=False, indent=1) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized, encoding="utf-8")
    return [row["gri_code"] for row in runtime]


def ensure_synced():
    if not F_GRI_LIBRARY.exists():
        raise FileNotFoundError(f"Không tìm thấy thư viện GRI chuẩn: {F_GRI_LIBRARY}")
    expected = hashlib.sha256(F_GRI_LIBRARY.read_bytes()).hexdigest()
    try:
        current = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        current = []
    if len(current) != 32 or any(row.get("library_sha256") != expected for row in current):
        sync()
    return json.loads(F_STANDARDS.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description="Đồng bộ taxonomy runtime từ thư viện GRI 32 mã")
    ap.add_argument("library", nargs="?", default=str(F_GRI_LIBRARY))
    args = ap.parse_args()
    updated = sync(args.library)
    print(f"Đã đồng bộ {len(updated)} mã từ thư viện chuẩn: {', '.join(updated)}")


if __name__ == "__main__":
    main()

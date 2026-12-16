"""Build a human-review queue for rare labels from train rows only.

Keyword matches are retrieval hints, never labels or training examples.
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from vigri.common import F_TRAIN, ROOT, read_jsonl


# Require multiple concept cues to avoid turning broad topic mentions into pseudo-labels.
_RULES = {
    "GRI 304-3": (
        (r"\b(phuc hoi|tai tao)\b",
         r"\b(sinh canh|da dang sinh hoc|loai ban dia|he sinh thai tu nhien|rung ngap man|khu bao ton)\b"),
    ),
    "GRI 308-2": (
        (r"\b(nha cung cap|nha thau|chuoi cung ung)\b",
         r"\b(tac dong moi truong|anh huong moi truong|vi pham moi truong)\b",
         r"\b(tieu cuc|xau|khong dap ung|khac phuc|chan dut|cham dut)\b"),
    ),
    "GRI 302-2": (
        (r"\b(nang luong|dien|nhien lieu)\b",
         r"\b(ngoai to chuc|ngoai cong ty|thuong nguon|ha nguon)\b"),
    ),
    "GRI 304-1": (
        (r"\b(khu bao ton|khu bao ve|khu du tru sinh quyen)\b",
         r"\b(dien tich|vi tri|gan ke|trong ranh gioi)\b"),
    ),
    "GRI 304-4": (
        (r"\b(danh sach|so luong)\b",
         r"\b(loai bi de doa|sach do|iucn|nguy cap|cuc ky nguy cap)\b"),
    ),
    "GRI 305-6": (
        (r"\b(ozone|ods|cfc|hcfc|halon)\b",
         r"\b(phat thai|tieu thu|loai bo|su dung)\b"),
    ),
}


def _fold(text):
    import unicodedata
    value = unicodedata.normalize("NFD", str(text or "").lower().replace("đ", "d"))
    return " ".join("".join(ch for ch in value if not unicodedata.combining(ch)).split())


def rare_label_matches(text):
    folded = _fold(text)
    matches = []
    for code, cue_groups in _RULES.items():
        if any(all(re.search(pattern, folded) for pattern in cues) for cues in cue_groups):
            matches.append(code)
    return matches


def build_queue(records, rare_codes=None, max_support=20):
    counts = Counter(code for row in records for code in row.get("labels", []))
    rare_codes = set(rare_codes or _RULES)
    output = []
    for row in records:
        text = row.get("target_text", "")
        existing = set(row.get("labels", []))
        for code in rare_label_matches(text):
            if code not in rare_codes or counts[code] > max_support or code in existing:
                continue
            output.append({"sample_id": row.get("sample_id", ""),
                           "company_id": row.get("company_id", ""),
                           "document_id": row.get("document_id", ""),
                           "gri_code_candidate": code,
                           "train_support": counts[code],
                           "target_text": text,
                           "current_labels": "; ".join(row.get("labels", [])),
                           "review_status": "PENDING_EXPERT_REVIEW",
                           "source_split": "train"})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=F_TRAIN)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data" / "qa" / "rare_label_adjudication_queue_2026-12-16.csv")
    parser.add_argument("--max-support", type=int, default=20)
    args = parser.parse_args()
    rows = build_queue(read_jsonl(args.input), max_support=args.max_support)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "company_id", "document_id", "gri_code_candidate", "train_support",
              "target_text", "current_labels", "review_status", "source_split"]
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} review candidates to {args.output}")


if __name__ == "__main__":
    main()

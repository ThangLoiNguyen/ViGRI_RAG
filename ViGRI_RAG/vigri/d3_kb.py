"""Bước 2 - D3: xây GRI Knowledge Base (mục 5, 5.1) có chống leakage (mục 6).

Ba loại thẻ:
  - standard        (normative): định nghĩa/yêu cầu GRI, từ kb/gri_env_standards.json
  - labeled_example (empirical): đoạn văn đã gán nhãn, CHỈ lấy từ TRAIN
  - hard_negative   : đoạn TRAIN không phải môi trường nhưng chứa từ khóa của nhãn -> "bẫy"

Dùng:
  python s2_build_kb.py
"""
import json
from collections import Counter, defaultdict

from vigri.common import (F_KNOWLEDGE, F_STANDARDS, F_TEST, F_TRAIN, F_VAL, OUT, char_ngrams, jaccard,
                    norm_text, read_jsonl, write_json, write_jsonl)

NEAR_DUP = 0.8          # mục 6: paraphrase gần nguyên văn của test cũng không được index
MAX_EXAMPLES = 8        # số thẻ ví dụ tối đa mỗi nhãn
MAX_HARD_NEG = 3


def standard_cards(standards):
    cards = []
    for s in standards:
        code = s["gri_code"]
        cards.append({
            "knowledge_id": f"{code.replace(' ', '_')}_STANDARD_01",
            "knowledge_type": "standard",
            "gri_code": code,
            "title_en": s["title_en"],
            "title_vi": s["title_vi"],
            "topic": s["topic"],
            "description": s["description"],
            "reporting_requirements": s["reporting_requirements"],
            "inclusion_cues": s["inclusion_cues"],
            "exclusion_notes": s["exclusion_notes"],
            "version": s["version"],
            # Diễn giải lại từ chuẩn GRI chính thức, không phải trích nguyên văn
            "source_type": "official_gri_paraphrased",
        })
    return cards


def main():
    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    train = read_jsonl(F_TRAIN)
    heldout = read_jsonl(F_VAL) + read_jsonl(F_TEST)
    heldout_ids = {r["sample_id"] for r in heldout}
    heldout_grams = [char_ngrams(r["target_text"]) for r in heldout if len(r["target_text"]) > 30]

    def leaks(text):
        g = char_ngrams(text)
        return any(jaccard(g, h) >= NEAR_DUP for h in heldout_grams)

    cards = standard_cards(standards)
    dropped = []

    # Empirical: chỉ từ TRAIN (mục 6)
    per_label = defaultdict(int)
    for r in train:
        assert r["sample_id"] not in heldout_ids
        for code in r["labels"]:
            if per_label[code] >= MAX_EXAMPLES:
                continue
            if leaks(r["target_text"]):
                dropped.append(r["sample_id"])
                continue
            per_label[code] += 1
            cards.append({
                "knowledge_id": f"{code.replace(' ', '_')}_EXAMPLE_{per_label[code]:02d}",
                "knowledge_type": "labeled_example",
                "example_id": r["sample_id"],
                "gri_code": code,
                "text": r["target_text"],
                "label": r["labels"],
                "evidence": r["evidence"].get(code, []),
                "source_type": "train_annotation",
            })

    # Hard negatives: mẫu âm trong TRAIN có chứa inclusion cue của nhãn
    neg_count = defaultdict(int)
    for r in train:
        if r["is_environmental"]:
            continue
        t = norm_text(r["target_text"])
        for s in standards:
            code = s["gri_code"]
            if neg_count[code] < MAX_HARD_NEG and any(norm_text(c) in t for c in s["inclusion_cues"]) \
                    and not leaks(r["target_text"]):
                neg_count[code] += 1
                cards.append({
                    "knowledge_id": f"{code.replace(' ', '_')}_HARDNEG_{neg_count[code]:02d}",
                    "knowledge_type": "hard_negative",
                    "example_id": r["sample_id"],
                    "gri_code": code,
                    "text": r["target_text"],
                    "label": [],
                    "source_type": "train_annotation",
                })
                break

    write_jsonl(F_KNOWLEDGE, cards)
    report = {
        "n_cards": len(cards),
        "by_type": Counter(c["knowledge_type"] for c in cards),
        "n_train_samples": len(train),
        "n_heldout_samples": len(heldout),
        "leakage_check": {
            "heldout_ids_in_kb": sorted({c.get("example_id") for c in cards} & heldout_ids),
            "dropped_near_duplicates": dropped,
        },
        "examples_per_label": dict(per_label),
        "labels_without_examples": sorted({s["gri_code"] for s in standards} - set(per_label)),
    }
    write_json(OUT / "d3_kb_report.json", report)
    print(f"{len(cards)} thẻ: {dict(report['by_type'])}")
    print(f"Leakage: {len(report['leakage_check']['heldout_ids_in_kb'])} sample val/test trong KB, "
          f"{len(dropped)} thẻ bị loại vì gần trùng test")
    if not train:
        print("Lưu ý: TRAIN rỗng -> KB chỉ có thẻ normative. Thêm file Excel của công ty khác và chạy lại s1 với --train.")


if __name__ == "__main__":
    main()

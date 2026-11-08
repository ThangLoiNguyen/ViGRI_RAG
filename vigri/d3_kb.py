"""Bước 2 - D3: xây GRI Knowledge Base (mục 5, 5.1) có chống leakage (mục 6).

Bốn loại thẻ:
  - standard        (normative): định nghĩa/yêu cầu GRI, từ kb/gri_env_standards.json
  - labeled_example (empirical): đoạn văn đã gán nhãn, CHỈ lấy từ TRAIN
  - hard_negative   : đoạn TRAIN không phải môi trường nhưng chứa từ khóa của nhãn -> "bẫy"
  - env_general     : đoạn TRAIN về môi trường nhưng KHÔNG có mã (cam kết, khẳng định chung, kế hoạch)
                      -> dạy LLM quy ước "môi trường chung thì không gán mã". Không đưa vào retriever.

Dùng:
  python -m vigri.d3_kb
"""
import json
from collections import Counter, defaultdict

from vigri.common import (F_KNOWLEDGE, F_STANDARDS, F_TEST, F_TRAIN, F_VAL, OUT, char_ngrams, jaccard,
                    norm_text, read_jsonl, write_json, write_jsonl)

NEAR_DUP = 0.8          # mục 6: paraphrase gần nguyên văn của test cũng không được index
MAX_EXAMPLES = 40       # số thẻ ví dụ tối đa mỗi nhãn (D5 chọn các ví dụ giống TARGET nhất)
MAX_HARD_NEG = 3
MAX_ENV_GENERAL = 80    # số thẻ "môi trường chung" tối đa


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


def build_cards(standards, train, heldout):
    """Dựng toàn bộ thẻ KB. Thẻ thực nghiệm chỉ lấy từ `train`; loại thẻ gần trùng `heldout` (mục 6).
    Trả về (cards, dropped_near_duplicates, examples_per_label)."""
    heldout_ids = {r["sample_id"] for r in heldout}
    heldout_grams = [char_ngrams(r["target_text"]) for r in heldout if len(r["target_text"]) > 30]

    def leaks(text):
        g = char_ngrams(text)
        return any(jaccard(g, h) >= NEAR_DUP for h in heldout_grams)

    cards = standard_cards(standards)
    dropped = []

    # Empirical: chỉ từ TRAIN (mục 6)
    per_label = defaultdict(int)
    seen = set()                                    # bỏ đoạn trùng nguyên văn (báo cáo hay lặp câu)
    for r in train:
        assert r["sample_id"] not in heldout_ids
        for code in r["labels"]:
            if per_label[code] >= MAX_EXAMPLES or (code, norm_text(r["target_text"])) in seen:
                continue
            if leaks(r["target_text"]):
                dropped.append(r["sample_id"])
                continue
            per_label[code] += 1
            seen.add((code, norm_text(r["target_text"])))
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

    # Môi trường chung: is_environmental = TRUE nhưng không có mã disclosure (quy ước gán nhãn của nhóm)
    n_general = 0
    for r in train:
        if n_general >= MAX_ENV_GENERAL:
            break
        if not r["is_environmental"] or r["labels"] or len(r["target_text"]) < 40 \
                or ("ENV", norm_text(r["target_text"])) in seen or leaks(r["target_text"]):
            continue
        seen.add(("ENV", norm_text(r["target_text"])))
        n_general += 1
        cards.append({
            "knowledge_id": f"ENV_GENERAL_{n_general:03d}",
            "knowledge_type": "env_general",
            "example_id": r["sample_id"],
            "gri_code": None,
            "text": r["target_text"],
            "label": [],
            "evidence": r["evidence"].get("ENV", []),
            "source_type": "train_annotation",
        })

    return cards, dropped, per_label


def main():
    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    train = read_jsonl(F_TRAIN)
    heldout = read_jsonl(F_VAL) + read_jsonl(F_TEST)
    heldout_ids = {r["sample_id"] for r in heldout}
    cards, dropped, per_label = build_cards(standards, train, heldout)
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

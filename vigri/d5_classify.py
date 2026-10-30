"""Bước 4 - D5: LLM phân loại trên candidate đã retrieve (mục 8, 9, 9.1-9.3).

- Prompt candidate-constrained: LLM chỉ được chọn trong top-k candidate (mục 8)
- Output JSON schema cố định (mục 9)
- Kiểm tra tự động: evidence ⊆ target (9.1), code ∈ candidates (8),
  decision ∈ {YES, NO, UNCERTAIN} (9.2), abstain nhất quán (9.3)
- Tùy chọn lọc trước bằng tầng A (baseline nhị phân môi trường): đoạn có p_env thấp không gửi LLM,
  được ghi là không môi trường (source = "prefilter"). Giúp giảm số lượt gọi LLM.

Backend: xem vigri/llm.py (claude-cli | anthropic | openai | manual).

Dùng:
  python -m vigri.d5_classify --sample-ids ACG_2025_00507
  python -m vigri.d5_classify --all --prefilter 0.2 --workers 4
  python -m vigri.d5_classify --env-only --n-neg 20 --backend openai --model gpt-4o-mini
"""
import argparse
import random
from concurrent.futures import ThreadPoolExecutor

from vigri.common import F_KNOWLEDGE, F_PRED, F_RETRIEVAL, OUT, PROC, is_substring, read_jsonl, write_jsonl
from vigri.llm import ManualPending, cached_call, extract_json

PROMPTS, RAW = OUT / "prompts", OUT / "llm_raw"
F_BASELINE = OUT / "baseline_predictions.jsonl"
DECISIONS = {"YES", "NO", "UNCERTAIN"}

OUTPUT_SCHEMA = """{
  "sample_id": "<sample_id>",
  "is_environmental": true | false,
  "predicted_labels": [
    {"gri_code": "<một code trong CANDIDATE>", "decision": "YES" | "UNCERTAIN",
     "confidence": <0..1>, "evidence": ["<chuỗi chép NGUYÊN VĂN từ TARGET>"], "reason": "<ngắn gọn>"}
  ],
  "rejected_candidates": [{"gri_code": "<code>", "decision": "NO"}],
  "abstain": true | false,
  "abstain_reason": "<chỉ khi abstain = true>"
}"""


def build_prompt(r, candidates, cards_by_code, examples_by_code, hardneg_by_code):
    section = " > ".join(x for x in [r["section_title"], r["subsection_title"]] if x)
    lines = [
        "TASK:",
        "Classify the TARGET Vietnamese disclosure into zero, one, or multiple candidate GRI labels.",
        "Chỉ được chọn trong các CANDIDATE bên dưới. PREVIOUS/NEXT chỉ là ngữ cảnh, KHÔNG gán nhãn dựa trên nội dung chỉ có ở PREVIOUS/NEXT.",
        "Chỉ gán khi TARGET thật sự công bố thông tin (số liệu, kết quả, biện pháp đã thực hiện). Kế hoạch chung, thành lập ban/nhóm, khẩu hiệu là nội dung quản trị -> không gán.",
        "Mỗi nhãn YES phải có evidence là chuỗi con chép nguyên văn từ TARGET (không sửa chữ, không tóm tắt).",
        "Nếu không candidate nào được TARGET hỗ trợ đủ mạnh: predicted_labels = [] và abstain = true.",
        "",
        "DOCUMENT CONTEXT:",
        f"Document: {r['document_id']} | Page: {r['page']} | Content type: {r['content_type']}",
        f"Section: {section}",
        "",
        "PREVIOUS:", r["previous_text"] or "(không có)",
        "",
        "TARGET:", r["target_text"],
        "",
        "NEXT:", r["next_text"] or "(không có)",
        "",
    ]
    for i, c in enumerate(candidates, 1):
        card = cards_by_code[c["gri_code"]]
        lines += [
            f"CANDIDATE {i}:",
            f"Code: {card['gri_code']} ({card['title_en']} / {card['title_vi']})",
            f"Definition: {card['description']}",
            f"Requirements: {'; '.join(card['reporting_requirements'])}",
            f"Include when: {', '.join(card['inclusion_cues'])}",
            f"Do NOT use when: {'; '.join(card['exclusion_notes']) or '-'}",
        ]
        for ex in examples_by_code.get(c["gri_code"], [])[:2]:
            lines.append(f"Labeled example: {ex['text'][:300]}")
        for hn in hardneg_by_code.get(c["gri_code"], [])[:1]:
            lines.append(f"Hard negative (KHÔNG thuộc nhãn này): {hn['text'][:300]}")
        lines.append("")
    lines += ["OUTPUT:", "Return valid JSON only, đúng schema sau:", OUTPUT_SCHEMA.replace("<sample_id>", r["sample_id"])]
    return "\n".join(lines)


def validate_output(out, r, candidates, strict_evidence=True):
    """Hậu kiểm theo mục 8, 9.1, 9.2, 9.3. Trả về output đã làm sạch + danh sách vi phạm."""
    cand = {c["gri_code"] for c in candidates}
    issues, labels = [], []
    for p in out.get("predicted_labels", []) or []:
        code, dec = p.get("gri_code"), str(p.get("decision", "YES")).upper()
        if code not in cand:
            issues.append(f"out_of_candidates:{code}")             # mục 8
            continue
        if dec not in DECISIONS:
            issues.append(f"bad_decision:{code}:{dec}")
            dec = "UNCERTAIN"
        ev_ok = [e for e in p.get("evidence", []) or [] if is_substring(e, r["target_text"])]
        ev_bad = [e for e in p.get("evidence", []) or [] if not is_substring(e, r["target_text"])]
        if ev_bad:
            issues.append(f"evidence_not_in_target:{code}")       # mục 9.1
        if dec == "YES" and not ev_ok and strict_evidence:
            issues.append(f"yes_without_valid_evidence:{code}")
            dec = "UNCERTAIN"
        labels.append({**p, "gri_code": code, "decision": dec, "evidence": ev_ok, "invalid_evidence": ev_bad})

    yes = [l for l in labels if l["decision"] == "YES"]
    abstain = bool(out.get("abstain", False))
    if abstain and yes:
        issues.append("abstain_but_has_yes")                       # mục 9.3
        abstain = False
    return {
        "sample_id": r["sample_id"],
        "is_environmental": bool(out.get("is_environmental", bool(yes))),
        "predicted_labels": labels,
        "final_labels": [l["gri_code"] for l in yes],              # chỉ YES được tính là dự đoán
        "rejected_candidates": out.get("rejected_candidates", []),
        "abstain": abstain or (not yes and not labels),
        "abstain_reason": out.get("abstain_reason", ""),
        "candidates": [c["gri_code"] for c in candidates],
        "validation_issues": issues,
        "source": "llm",
    }


def load_kb():
    kb = read_jsonl(F_KNOWLEDGE)
    cards = {c["gri_code"]: c for c in kb if c["knowledge_type"] == "standard"}
    examples, hardneg = {}, {}
    for c in kb:
        if c["knowledge_type"] == "labeled_example":
            examples.setdefault(c["gri_code"], []).append(c)
        elif c["knowledge_type"] == "hard_negative":
            hardneg.setdefault(c["gri_code"], []).append(c)
    return cards, examples, hardneg


def classify_one(r, candidates, kb, backend="claude-cli", model=None):
    """Phân loại một sample (dùng chung cho pipeline và app demo)."""
    sid = r["sample_id"]
    prompt = build_prompt(r, candidates, *kb)
    text = cached_call(prompt, RAW / f"{sid}.json", backend, model, prompt_path=PROMPTS / f"{sid}.txt")
    try:
        out = extract_json(text)
    except Exception as e:
        return {"sample_id": sid, "error": str(e), "final_labels": [], "predicted_labels": [], "abstain": True,
                "is_environmental": False, "candidates": [c["gri_code"] for c in candidates],
                "validation_issues": ["parse_error"], "source": "llm"}
    return validate_output(out, r, candidates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample-ids", nargs="*")
    ap.add_argument("--all", action="store_true", help="chạy toàn bộ split")
    ap.add_argument("--env-only", action="store_true", help="chạy mọi sample có is_environmental=True")
    ap.add_argument("--n-neg", type=int, default=0, help="thêm n mẫu âm ngẫu nhiên")
    ap.add_argument("--prefilter", type=float, default=None,
                    help="ngưỡng p_env của baseline tầng A; đoạn thấp hơn không gửi LLM")
    ap.add_argument("--query-type", default="Q2", help="lấy candidate từ query nào (mục 4.1)")
    ap.add_argument("--backend", choices=["claude-cli", "anthropic", "openai", "ollama", "manual"], default="claude-cli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    samples = {r["sample_id"]: r for r in read_jsonl(PROC / f"{a.split}.jsonl")}
    if a.sample_ids:
        ids = a.sample_ids
    elif a.all:
        ids = list(samples)
    else:
        ids = [s for s, r in samples.items() if r["is_environmental"]] if a.env_only else []
        negs = [s for s, r in samples.items() if not r["is_environmental"]]
        ids += random.Random(42).sample(negs, min(a.n_neg, len(negs)))

    retr = {r["sample_id"]: r for r in read_jsonl(F_RETRIEVAL) if r["query_type"] == a.query_type}
    kb = load_kb()

    skipped = []
    if a.prefilter is not None and not F_BASELINE.exists():
        print("⚠ Chưa có baseline tầng A -> không lọc trước, gửi LLM toàn bộ sample đã chọn")
    elif a.prefilter is not None:
        p_env = {p["sample_id"]: p["p_env"] for p in read_jsonl(F_BASELINE)}
        skipped = [s for s in ids if p_env.get(s, 1.0) < a.prefilter]
        ids = [s for s in ids if p_env.get(s, 1.0) >= a.prefilter]
        print(f"Lọc tầng A (p_env < {a.prefilter}): bỏ qua {len(skipped)}, gửi LLM {len(ids)}")

    def run(sid):
        try:
            res = classify_one(samples[sid], retr[sid]["candidates"], kb, a.backend, a.model)
        except ManualPending:
            return None
        except Exception as e:
            print(f"{sid}: lỗi {e}")
            return None
        res["query_type"] = a.query_type
        return res

    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(run, ids))
    for sid in skipped:
        results.append({"sample_id": sid, "is_environmental": False, "predicted_labels": [], "final_labels": [],
                        "abstain": True, "candidates": [c["gri_code"] for c in retr[sid]["candidates"]],
                        "validation_issues": [], "source": "prefilter", "query_type": a.query_type})

    old = {p["sample_id"]: p for p in read_jsonl(F_PRED)} if F_PRED.exists() else {}
    for res in results:
        if res:
            old[res["sample_id"]] = res
    write_jsonl(F_PRED, old.values())
    done = [r for r in results if r]
    print(f"Xong {len(done)}/{len(ids) + len(skipped)} sample -> {F_PRED}")
    if a.backend == "manual" and len(done) < len(ids) + len(skipped):
        print(f"Prompt đã ghi ở {PROMPTS}. Dán vào chatbot, lưu JSON trả lời vào {RAW}/<sample_id>.json rồi chạy lại.")


if __name__ == "__main__":
    main()

"""Bước 4 - D5: LLM phân loại trên candidate đã retrieve (mục 8, 9, 9.1-9.3).

- Prompt candidate-constrained: LLM chỉ được chọn trong candidate (mục 8)
- Candidate = top-k của retriever + các nhãn baseline (TF-IDF + LR, học từ nhãn TRAIN) chấm điểm cao
  (--fuse-baseline). Baseline bắt được cách gán nhãn của nhóm, retriever bắt được ngữ nghĩa thẻ GRI.
- Prompt đưa vào quy ước gán nhãn của nhóm: ví dụ "môi trường chung" (không gán mã) và ví dụ đã gán
  nhãn giống TARGET nhất cho từng candidate (few-shot động, chỉ lấy từ TRAIN - mục 6)
- Output JSON schema cố định (mục 9)
- Kiểm tra tự động: evidence ⊆ target (9.1), code ∈ candidates (8),
  decision ∈ {YES, NO, UNCERTAIN} (9.2), abstain nhất quán (9.3)
- Tùy chọn lọc trước bằng tầng A (baseline nhị phân môi trường): đoạn có p_env thấp không gửi LLM,
  được ghi là không môi trường (source = "prefilter"). Giúp giảm số lượt gọi LLM.

Backend: xem vigri/llm.py (ollama | openai | anthropic | claude-cli | manual).

Dùng:
  python -m vigri.d5_classify --env-only --n-neg 20 --query-type Q1 --backend ollama --model qwen2.5:7b
  python -m vigri.d5_classify --all --prefilter 0.7 --workers 1 --backend ollama --model qwen2.5:7b
  python -m vigri.d5_classify --env-only --n-neg 20 --fuse-baseline 0      # tắt kết hợp baseline
"""
import argparse
import random
from concurrent.futures import ThreadPoolExecutor

from vigri.common import (F_KNOWLEDGE, F_PRED, F_RETRIEVAL, OUT, PROC, char_ngrams, clean_reason, is_substring,
                          jaccard, read_jsonl, write_jsonl)
from vigri.llm import ManualPending, cached_call, check_ollama, extract_json
from vigri.rules import is_commitment, topic_mismatch

PROMPTS, RAW = OUT / "prompts", OUT / "llm_raw"
F_BASELINE = OUT / "baseline_predictions.jsonl"
DECISIONS = {"YES", "NO", "UNCERTAIN"}
N_GENERAL_SHOTS = 3      # số ví dụ "môi trường chung" đưa vào prompt
N_LABEL_SHOTS = 2        # số ví dụ đã gán nhãn cho mỗi candidate

OUTPUT_SCHEMA = """{
  "sample_id": "<sample_id>",
  "is_environmental": true | false,
  "predicted_labels": [
    {"gri_code": "<một code trong danh sách được phép>", "decision": "YES" | "UNCERTAIN",
     "confidence": <0..1>, "evidence": ["<cụm ngắn chép NGUYÊN VĂN từ TARGET>"], "reason": "<lý do ngắn bằng TIẾNG VIỆT>"}
  ],
  "rejected_candidates": [{"gri_code": "<code>", "decision": "NO"}],
  "abstain": true | false,
  "abstain_reason": "<chỉ khi abstain = true>"
}"""

RULES = """QUY TẮC GÁN NHÃN (theo quy ước của bộ dữ liệu):
1. Chỉ gán mã khi TARGET CÔNG BỐ CỤ THỂ nội dung của mã đó: số liệu, kết quả, hoặc biện pháp/hoạt động cụ thể đã thực hiện.
2. Câu CHUNG CHUNG thì KHÔNG gán mã: cam kết, khẳng định "luôn tuân thủ / luôn bảo vệ môi trường", nâng cao nhận thức, định hướng, kế hoạch, thành lập ban/nhóm, khẩu hiệu. Khi đó: predicted_labels = [], is_environmental = true, abstain = true. Xem các VÍ DỤ MÔI TRƯỜNG CHUNG bên dưới.
3. Ưu tiên MỘT nhãn chính. Chỉ thêm nhãn phụ khi TARGET có câu bằng chứng riêng cho nhãn đó.
4. Phân biệt các nhãn dễ nhầm:
   - 302 (năng lượng) = lượng điện/nhiên liệu tiêu thụ hoặc tiết kiệm; 305 (phát thải) = khí nhà kính, CO2, khí thải. Nói về phát thải thì KHÔNG gán 302.
   - 302-1 = số liệu tiêu thụ năng lượng; 302-4 = biện pháp/kết quả GIẢM, tiết kiệm năng lượng. Giảm chi phí chung chung không có năng lượng thì không gán 302.
   - 303 = nước, nước thải; 306 = chất thải rắn, chất thải nguy hại, phế liệu.
   - 307 = tuân thủ / vi phạm pháp luật môi trường; 308 = CHỈ khi nói về NHÀ CUNG CẤP.
   - Nguyên liệu chính dùng để sản xuất (sữa tươi, nông sản, thức ăn chăn nuôi, gỗ...) CÓ NÊU khối lượng/thể tích -> 301-1. Chỉ nói giá, chi phí nguyên liệu -> không gán.
5. PREVIOUS/NEXT chỉ là ngữ cảnh; không gán nhãn dựa trên nội dung chỉ có ở PREVIOUS/NEXT.
6. evidence: cụm NGẮN NHẤT (tối đa khoảng 30 từ) chép nguyên văn từ TARGET, không sửa chữ, không tóm tắt.
7. Chỉ được chọn mã trong danh sách CANDIDATE. Nếu không candidate nào được TARGET hỗ trợ đủ mạnh: predicted_labels = [] và abstain = true.
8. Trường "reason" và "abstain_reason" PHẢI viết bằng TIẾNG VIỆT. Không dùng tiếng Trung, không dùng tiếng Anh."""


# ---------------------------------------------------------------- knowledge base & few-shot
_GRAMS = {}


def _grams(card):
    key = card["knowledge_id"]
    if key not in _GRAMS:
        _GRAMS[key] = char_ngrams(card["text"])
    return _GRAMS[key]


def nearest(target_text, cards, k):
    """k thẻ có văn bản giống TARGET nhất (Jaccard 3-gram ký tự)."""
    if not cards or k <= 0:
        return []
    g = char_ngrams(target_text)
    return sorted(cards, key=lambda c: -jaccard(g, _grams(c)))[:k]


def load_kb():
    """Trả về dict: cards (thẻ GRI), examples/hardneg theo mã, general (môi trường chung)."""
    return kb_from_cards(read_jsonl(F_KNOWLEDGE))


def kb_from_cards(kb):
    out = {"cards": {}, "examples": {}, "hardneg": {}, "general": []}
    for c in kb:
        t = c["knowledge_type"]
        if t == "standard":
            out["cards"][c["gri_code"]] = c
        elif t == "labeled_example":
            out["examples"].setdefault(c["gri_code"], []).append(c)
        elif t == "hard_negative":
            out["hardneg"].setdefault(c["gri_code"], []).append(c)
        elif t == "env_general":
            out["general"].append(c)
    return out


# ---------------------------------------------------------------- candidate fusion (cải tiến ①)
def load_baseline_scores():
    if not F_BASELINE.exists():
        return {}
    return {p["sample_id"]: p.get("label_scores", {}) for p in read_jsonl(F_BASELINE)}


def fuse_candidates(retr_cands, label_scores, n_extra=3, min_score=0.3):
    """Ứng viên = top-k retriever + tối đa n_extra nhãn baseline có điểm >= min_score.
    Thứ tự: nhãn cả hai cùng chọn -> chỉ retriever -> chỉ baseline (theo điểm)."""
    scores = label_scores or {}
    base_top = [c for c, s in sorted(scores.items(), key=lambda x: -x[1]) if s >= min_score]
    retr_codes = [c["gri_code"] for c in retr_cands]
    both = [c for c in retr_cands if c["gri_code"] in base_top]
    retr_only = [c for c in retr_cands if c["gri_code"] not in base_top]
    extra = [c for c in base_top if c not in retr_codes][:max(n_extra, 0)]
    fused = [{**c, "source": "retriever+baseline", "baseline_score": round(scores[c["gri_code"]], 4)} for c in both]
    fused += [{**c, "source": "retriever", "baseline_score": round(scores.get(c["gri_code"], 0.0), 4)}
              for c in retr_only]
    fused += [{"gri_code": c, "source": "baseline", "baseline_score": round(scores[c], 4)} for c in extra]
    return fused


# ---------------------------------------------------------------- prompt
def build_prompt(r, candidates, kb):
    section = " > ".join(x for x in [r["section_title"], r["subsection_title"]] if x)
    lines = [
        "TASK:",
        "Classify the TARGET Vietnamese disclosure into zero, one, or multiple candidate GRI labels.",
        "",
        RULES,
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
    general = nearest(r["target_text"], kb["general"], N_GENERAL_SHOTS)
    if general:
        lines.append("VÍ DỤ MÔI TRƯỜNG CHUNG (có nói về môi trường nhưng KHÔNG gán mã nào):")
        lines += [f"- {g['text'][:300]}" for g in general]
        lines.append("")
    for i, c in enumerate(candidates, 1):
        card = kb["cards"][c["gri_code"]]
        lines += [
            f"CANDIDATE {i}:",
            f"Code: {card['gri_code']} ({card['title_en']} / {card['title_vi']})",
            f"Definition: {card['description']}",
            f"Requirements: {'; '.join(card['reporting_requirements'])}",
            f"Include when: {', '.join(card['inclusion_cues'])}",
            f"Do NOT use when: {'; '.join(card['exclusion_notes']) or '-'}",
        ]
        for ex in nearest(r["target_text"], kb["examples"].get(c["gri_code"], []), N_LABEL_SHOTS):
            lines.append(f"Ví dụ đã gán {card['gri_code']}: {ex['text'][:300]}")
        for hn in kb["hardneg"].get(c["gri_code"], [])[:1]:
            lines.append(f"Hard negative (KHÔNG thuộc nhãn này): {hn['text'][:300]}")
        lines.append("")
    allowed = ", ".join(c["gri_code"] for c in candidates)
    lines += [
        f"DANH SÁCH MÃ ĐƯỢC PHÉP: {allowed}. Không dùng mã nào khác.",
        "",
        "OUTPUT:", "Return valid JSON only, đúng schema sau:", OUTPUT_SCHEMA.replace("<sample_id>", r["sample_id"]),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- hậu kiểm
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
        evidence = p.get("evidence", []) or []
        if isinstance(evidence, str):
            evidence = [evidence]
        ev_ok = [e for e in evidence if is_substring(e, r["target_text"])]
        ev_bad = [e for e in evidence if not is_substring(e, r["target_text"])]
        if ev_bad:
            issues.append(f"evidence_not_in_target:{code}")       # mục 9.1
        if dec == "YES" and not ev_ok and strict_evidence:
            issues.append(f"yes_without_valid_evidence:{code}")
            dec = "UNCERTAIN"
        # Luật theo cây quyết định (vigri/rules.py)
        if dec == "YES" and ev_ok and all(is_commitment(e) for e in ev_ok):
            issues.append(f"evidence_is_commitment_only:{code}")       # B2: cam kết/khẳng định chung -> ENV
            dec = "UNCERTAIN"
        if dec == "YES" and topic_mismatch(r["target_text"], code):
            issues.append(f"topic_mismatch:{code}")                    # không có từ khóa của nhánh
            dec = "UNCERTAIN"
        reason, hidden = clean_reason(p.get("reason"))
        if hidden:
            issues.append(f"reason_not_vietnamese:{code}")
        labels.append({**p, "gri_code": code, "decision": dec, "evidence": ev_ok, "invalid_evidence": ev_bad,
                       "reason": reason})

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
        "abstain_reason": clean_reason(out.get("abstain_reason", ""))[0],
        "candidates": [c["gri_code"] for c in candidates],
        "validation_issues": issues,
        "source": "llm",
    }


def classify_one(r, candidates, kb, backend="ollama", model=None):
    """Phân loại một sample (dùng chung cho pipeline và app demo)."""
    sid = r["sample_id"]
    prompt = build_prompt(r, candidates, kb)
    text = cached_call(prompt, RAW / f"{sid}.json", backend, model, prompt_path=PROMPTS / f"{sid}.txt",
                       json_mode=True)
    try:
        out = extract_json(text)
        if isinstance(out, list):
            out = out[0] if out else {}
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
    ap.add_argument("--query-type", default="Q1", help="lấy candidate từ query nào (mục 4.1)")
    ap.add_argument("--fuse-baseline", type=int, default=3,
                    help="thêm tối đa n nhãn baseline vào candidate (0 = chỉ dùng retriever)")
    ap.add_argument("--fuse-min-score", type=float, default=0.3, help="điểm baseline tối thiểu để được thêm")
    ap.add_argument("--backend", choices=["ollama", "openai", "anthropic", "claude-cli", "manual"], default="ollama")
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    if a.backend == "ollama":
        err = check_ollama(a.model)
        if err:
            raise SystemExit(f"✗ {err}")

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
    base_scores = load_baseline_scores() if a.fuse_baseline > 0 else {}
    if a.fuse_baseline > 0 and not base_scores:
        print("⚠ Chưa có outputs/baseline_predictions.jsonl -> chỉ dùng candidate của retriever")
    print(f"Candidate: retriever {a.query_type}" + (f" + tối đa {a.fuse_baseline} nhãn baseline "
                                                     f"(điểm >= {a.fuse_min_score})" if base_scores else "")
          + f" | ví dụ môi trường chung trong KB: {len(kb['general'])}")

    def candidates_of(sid):
        return fuse_candidates(retr[sid]["candidates"], base_scores.get(sid), a.fuse_baseline, a.fuse_min_score)

    skipped = []
    if a.prefilter is not None and not F_BASELINE.exists():
        print("⚠ Chưa có baseline tầng A -> không lọc trước, gửi LLM toàn bộ sample đã chọn")
    elif a.prefilter is not None:
        p_env = {p["sample_id"]: p["p_env"] for p in read_jsonl(F_BASELINE)}
        skipped = [s for s in ids if p_env.get(s, 1.0) < a.prefilter]
        ids = [s for s in ids if p_env.get(s, 1.0) >= a.prefilter]
        print(f"Lọc tầng A (p_env < {a.prefilter}): bỏ qua {len(skipped)}, gửi LLM {len(ids)}")

    def run(sid):
        cands = candidates_of(sid)
        try:
            res = classify_one(samples[sid], cands, kb, a.backend, a.model)
        except ManualPending:
            return None
        except Exception as e:
            print(f"{sid}: lỗi {e}")
            return None
        res["query_type"] = a.query_type
        res["retriever_candidates"] = [c["gri_code"] for c in retr[sid]["candidates"]]
        res["candidate_sources"] = {c["gri_code"]: c["source"] for c in cands}
        return res

    with ThreadPoolExecutor(a.workers) as ex:
        results = []
        for i, res in enumerate(ex.map(run, ids), 1):
            results.append(res)
            if i % 5 == 0 or i == len(ids):
                print(f"  ... {i}/{len(ids)} sample", flush=True)
    for sid in skipped:
        results.append({"sample_id": sid, "is_environmental": False, "predicted_labels": [], "final_labels": [],
                        "abstain": True, "candidates": [c["gri_code"] for c in candidates_of(sid)],
                        "retriever_candidates": [c["gri_code"] for c in retr[sid]["candidates"]],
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

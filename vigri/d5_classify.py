"""D5: chuẩn bị đầu vào cho LLM - candidate và ví dụ few-shot.

- Candidate = top-k của retriever + các nhãn baseline (TF-IDF + LR, học từ nhãn của nhóm) chấm điểm cao.
  Baseline bắt được cách gán nhãn của nhóm, retriever bắt được ngữ nghĩa thẻ GRI.
- Prompt đưa vào ví dụ "môi trường chung" (không gán mã) và ví dụ đã gán nhãn giống đoạn cần gán nhất
  cho từng candidate (few-shot động).
Prompt mức block và hậu kiểm nằm trong vigri/label_excel.py.
"""
from vigri.common import char_ngrams, jaccard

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


def kb_from_cards(kb, contrasts=None):
    """Trả về dict: cards (thẻ GRI theo mã), examples/hardneg theo mã, general (môi trường chung)."""
    out = {"cards": {}, "examples": {}, "hardneg": {}, "general": [],
           "contrasts": list(contrasts or [])}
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


def limit_candidates_by_standard(candidate_lists, max_candidates=7):
    """Merge/rank candidates, preserving the best candidate from each parent standard."""
    from collections import defaultdict

    from vigri.common import to_standard

    scores = defaultdict(float)
    for candidates in candidate_lists:
        for rank, candidate in enumerate(candidates):
            code = candidate["gri_code"]
            scores[code] += 1.0 / (rank + 1) + float(candidate.get("baseline_score", 0.0))
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    chosen, parents = [], set()
    for code, score in ranked:
        parent = to_standard(code)
        if parent not in parents and len(chosen) < max_candidates:
            chosen.append((code, score))
            parents.add(parent)
    for item in ranked:
        if len(chosen) >= max_candidates:
            break
        if item[0] not in {code for code, _ in chosen}:
            chosen.append(item)
    chosen.sort(key=lambda item: (-item[1], item[0]))
    return [code for code, _ in chosen]

"""D4: Retriever phân cấp standard -> mã GRI candidate cho mỗi block.

- Mỗi thẻ kiến thức được chia thành chunk (định nghĩa, yêu cầu công bố, dấu hiệu nhận biết, ví dụ đã gán)
- Retrieve ở mức chunk, gộp về mức nhãn: S(g) = max_{d ∈ D_g} sim(query, d)
- Retriever: TF-IDF (word + char n-gram), chạy offline trên CPU.
"""
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DEFAULT_SCORE_FLOOR = 0.015
DEFAULT_RELATIVE_THRESHOLD = 0.55
DEFAULT_MAX_STANDARDS = 4
DEFAULT_MAX_CANDIDATES = 7
DEFAULT_GLOBAL_HEDGE = 2


def build_query(r):
    """Query là văn bản của block, có tag [TARGET]."""
    return f"[TARGET]\n{r['target_text']}"


def card_chunks(card):
    """Một nhãn có nhiều chunk (definition, requirements, cues, examples).
    Hard negative KHÔNG được index để cộng điểm cho nhãn; chúng chỉ dùng trong prompt."""
    kid, code, t = card["knowledge_id"], card["gri_code"], card["knowledge_type"]
    if t == "standard":
        return [
            (kid, code, "definition", f"{card['title_vi']}. {card['title_en']}. {card['description']}"),
            (kid, code, "requirements", f"{card['title_vi']}. " + "; ".join(card["reporting_requirements"])),
            (kid, code, "inclusion_cues", f"{card['title_vi']}: " + ", ".join(card["inclusion_cues"])),
        ]
    if t == "labeled_example":
        return [(kid, code, "example", card["text"])]
    return []


class TfidfBackend:
    def fit(self, texts):
        self.vecs = [
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        ]
        self.D = normalize(hstack([v.fit_transform(texts) for v in self.vecs]).tocsr())
        self.fitted = True
        return self

    def score(self, queries):
        Q = normalize(hstack([v.transform(queries) for v in self.vecs]).tocsr())
        return (Q @ self.D.T).toarray()


def retrieve(samples, kb, top_k=5, backend=None):
    """Top-k mã GRI cho từng block (samples: bản ghi có target_text, kb: danh sách thẻ)."""
    chunks = [c for card in kb for c in card_chunks(card)]
    backend = backend or TfidfBackend()
    if not getattr(backend, "fitted", False):
        backend.fit([c[3] for c in chunks])
    queries = [build_query(r) for r in samples]
    S = backend.score(queries)
    results = []
    for r, q, row in zip(samples, queries, S):
        best = {}                                     # gri_code -> (score, knowledge_id, chunk_type)
        for (kid, code, ctype, _), s in zip(chunks, row):
            if code not in best or s > best[code][0]:
                best[code] = (float(s), kid, ctype)  # S(g) = max over chunks of g
        ranked = sorted(best.items(), key=lambda x: -x[1][0])[:top_k]
        results.append({
            "sample_id": r["sample_id"],
            "query": q,
            "top_k": top_k,
            "candidates": [
                {"rank": i + 1, "gri_code": code, "retrieval_score": round(s, 4),
                 "knowledge_id": kid, "matched_chunk": ctype}
                for i, (code, (s, kid, ctype)) in enumerate(ranked)
            ],
        })
    return results


def retrieve_hierarchical(samples, kb, *, score_floor=DEFAULT_SCORE_FLOOR,
                          relative_threshold=DEFAULT_RELATIVE_THRESHOLD,
                          max_standards=DEFAULT_MAX_STANDARDS,
                          max_candidates=DEFAULT_MAX_CANDIDATES,
                          global_hedge=DEFAULT_GLOBAL_HEDGE, backend=None,
                          scored_profiles=None):
    """Retrieve theo standard rồi disclosure, giữ một số mã toàn cục làm hedge.

    TF-IDF cosine không phải xác suất: score_floor là ngưỡng relevance tuyệt đối,
    còn relative_threshold giữ candidate gần điểm cao nhất trong standard. Mỗi
    standard được xếp hạng bằng điểm cao nhất của các disclosure con.
    """
    chunks = [c for card in kb for c in card_chunks(card)]
    if not chunks:
        return [{"sample_id": r["sample_id"], "query": build_query(r), "top_k": 0,
                 "selected_standards": [], "candidates": []} for r in samples]
    queries = [build_query(r) for r in samples]
    if scored_profiles is None:
        scored_profiles, _ = score_hierarchical_profiles(samples, kb, backend)
    outputs = []
    for record, query, best in zip(samples, queries, scored_profiles):
        standards = {}
        for code, entry in best.items():
            standard = code.split("-")[0]
            if standard not in standards or entry[0] > standards[standard][0]:
                standards[standard] = (entry[0], code)
        ranked_standards = sorted(standards.items(), key=lambda item: (-item[1][0], item[0]))
        selected = [std for std, (score, _) in ranked_standards
                    if score >= score_floor and score >= ranked_standards[0][1][0] * relative_threshold]
        selected = selected[:max_standards]
        if not selected and ranked_standards:
            selected = [ranked_standards[0][0]]

        parent_best = []
        branch_extras = []
        for std in selected:
            branch = sorted(((code, entry) for code, entry in best.items()
                             if code.split("-")[0] == std), key=lambda item: (-item[1][0], item[0]))
            branch_top = branch[0][1][0] if branch else 0.0
            eligible = [item for item in branch if item[1][0] >= score_floor
                        and item[1][0] >= branch_top * relative_threshold]
            if not eligible and branch:
                eligible = branch[:1]
            if eligible:
                parent_best.append(eligible[0])
                branch_extras.extend(item for item in eligible[1:2])

        global_pool = [(code, entry) for code, entry in best.items()
                       if code.split("-")[0] not in selected]
        global_pool.sort(key=lambda item: (-item[1][0], item[0]))
        hedge = [item for item in global_pool if item[1][0] >= score_floor][:global_hedge]
        # Reserve candidates for selected parents and cross-parent hedges before filling extras.
        chosen = parent_best[:max_candidates]
        for item in hedge:
            if len(chosen) >= max_candidates:
                break
            if item[0] not in {code for code, _ in chosen}:
                chosen.append(item)
        for item in sorted(branch_extras, key=lambda value: (-value[1][0], value[0])):
            if len(chosen) >= max_candidates:
                break
            if item[0] not in {code for code, _ in chosen}:
                chosen.append(item)
        chosen.sort(key=lambda item: (-item[1][0], item[0]))
        outputs.append({
            "sample_id": record["sample_id"], "query": query,
            "retrieval_policy": {"score_floor": score_floor, "relative_threshold": relative_threshold,
                                 "max_standards": max_standards, "global_hedge": global_hedge},
            "selected_standards": selected,
            "standard_scores": {std: round(score, 4) for std, (score, _) in ranked_standards},
            "candidates": [
                {"rank": rank, "gri_code": code, "retrieval_score": round(entry[0], 4),
                 "knowledge_id": entry[1], "matched_chunk": entry[2],
                 "parent_standard": code.split("-")[0],
                 "retrieval_role": "standard_child" if code.split("-")[0] in selected else "global_hedge"}
                for rank, (code, entry) in enumerate(chosen, 1)
            ],
        })
    return outputs


def score_hierarchical_profiles(samples, kb, backend=None):
    """Tính similarity một lần, rồi gom điểm chunk tốt nhất cho mỗi mã.

    Các lần thử policy khác nhau có thể dùng lại profiles mà không tính lại TF-IDF.
    """
    chunks = [c for card in kb for c in card_chunks(card)]
    if not chunks:
        return ([{} for _ in samples], backend)
    backend = backend or TfidfBackend()
    if not getattr(backend, "fitted", False):
        backend.fit([c[3] for c in chunks])
    matrix = backend.score([build_query(r) for r in samples])
    profiles = []
    for row in matrix:
        best = {}
        for (kid, code, chunk_type, _), raw_score in zip(chunks, row):
            score = float(raw_score)
            if code not in best or score > best[code][0]:
                best[code] = (score, kid, chunk_type)
        profiles.append(best)
    return profiles, backend

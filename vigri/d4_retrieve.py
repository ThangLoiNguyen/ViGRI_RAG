"""D4: Retriever trả top-k mã GRI candidate cho mỗi block.

- Mỗi thẻ kiến thức được chia thành chunk (định nghĩa, yêu cầu công bố, dấu hiệu nhận biết, ví dụ đã gán)
- Retrieve ở mức chunk, gộp về mức nhãn: S(g) = max_{d ∈ D_g} sim(query, d)
- Retriever: TF-IDF (word + char n-gram), chạy offline trên CPU.
"""
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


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
        return self

    def score(self, queries):
        Q = normalize(hstack([v.transform(queries) for v in self.vecs]).tocsr())
        return (Q @ self.D.T).toarray()


def retrieve(samples, kb, top_k=5, backend=None):
    """Top-k mã GRI cho từng block (samples: bản ghi có target_text, kb: danh sách thẻ)."""
    chunks = [c for card in kb for c in card_chunks(card)]
    backend = (backend or TfidfBackend()).fit([c[3] for c in chunks])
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

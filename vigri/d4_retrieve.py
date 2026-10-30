"""Bước 3 - D4: Retriever trả top-k GRI candidate (mục 4, 4.1, 7, 7.1).

- Query có tag rõ ràng [SECTION]/[PREVIOUS]/[TARGET]/[NEXT] (mục 4)
- Ba kiểu query Q1/Q2/Q3 để làm ablation (mục 4.1)
- Retrieve ở mức chunk, gộp về mức nhãn: S(g) = max_{d ∈ D_g} sim(query, d) (mục 7.1)
- Metric: Recall@1/3/5, MRR (mục 7)

Retriever mặc định: TF-IDF (word + char n-gram), chạy offline. Có thể thay bằng
embedding (vd. bge-m3, multilingual-e5) qua --backend sbert nếu máy có model.

Dùng:
  python s3_retrieve.py                       # chạy trên TEST, cả Q1/Q2/Q3
  python s3_retrieve.py --split test --top-k 5 --backend sbert --model BAAI/bge-m3
"""
import argparse
from collections import defaultdict

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from vigri.common import F_KNOWLEDGE, F_RETRIEVAL, OUT, PROC, read_jsonl, write_json, write_jsonl

QUERY_TYPES = ["Q1", "Q2", "Q3"]


def build_query(r, qtype):
    """Mục 4: nối có tag, không nối thành chuỗi không phân biệt."""
    section = " > ".join(x for x in [r["section_title"], r["subsection_title"]] if x)
    parts = []
    if qtype in ("Q2", "Q3"):
        parts.append(f"[SECTION]\n{section}")
    if qtype == "Q3" and r["previous_text"]:
        parts.append(f"[PREVIOUS]\n{r['previous_text']}")
    parts.append(f"[TARGET]\n{r['target_text']}")
    if qtype == "Q3" and r["next_text"]:
        parts.append(f"[NEXT]\n{r['next_text']}")
    return "\n\n".join(parts)


def card_chunks(card):
    """Mục 7.1: một nhãn có nhiều chunk (definition, requirements, cues, examples).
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


class SbertBackend:
    """Embedding retriever. Tự dùng GPU nếu có (RTX 4050 6GB: bge-m3 fp16 ~2.3GB VRAM)."""

    def __init__(self, model):
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = SentenceTransformer(model, device=device)
        if device == "cuda":
            self.m.half()
        # họ model e5 cần tiền tố "query: " / "passage: "
        self.qp, self.dp = ("query: ", "passage: ") if "e5" in model.lower() else ("", "")
        self.m.max_seq_length = 512

    def fit(self, texts):
        self.D = self.m.encode([self.dp + t for t in texts], normalize_embeddings=True, batch_size=16)
        return self

    def score(self, queries):
        return self.m.encode([self.qp + q for q in queries], normalize_embeddings=True, batch_size=16) @ self.D.T


def retrieve(samples, kb, qtype, top_k, backend):
    chunks = [c for card in kb for c in card_chunks(card)]
    backend.fit([c[3] for c in chunks])
    queries = [build_query(r, qtype) for r in samples]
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
            "query_type": qtype,
            "query": q,
            "top_k": top_k,
            "candidates": [
                {"rank": i + 1, "gri_code": code, "retrieval_score": round(s, 4),
                 "knowledge_id": kid, "matched_chunk": ctype}
                for i, (code, (s, kid, ctype)) in enumerate(ranked)
            ],
        })
    return results


def retrieval_metrics(results, gold_by_id, ks=(1, 3, 5)):
    """Chỉ tính trên sample có gold disclosure. Recall@k = |gold ∩ topk| / |gold|."""
    rec = defaultdict(list)
    rr = []
    for res in results:
        gold = set(gold_by_id[res["sample_id"]])
        if not gold:
            continue
        ranked = [c["gri_code"] for c in res["candidates"]]
        for k in ks:
            rec[k].append(len(gold & set(ranked[:k])) / len(gold))
        first = next((i + 1 for i, c in enumerate(ranked) if c in gold), None)
        rr.append(1 / first if first else 0.0)
    out = {f"Recall@{k}": round(float(np.mean(v)), 4) for k, v in rec.items()}
    out["MRR"] = round(float(np.mean(rr)), 4) if rr else None
    out["n_eval"] = len(rr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--backend", choices=["tfidf", "sbert"], default="tfidf")
    ap.add_argument("--model", default="BAAI/bge-m3")
    a = ap.parse_args()

    samples = read_jsonl(PROC / f"{a.split}.jsonl")
    if not samples:
        raise SystemExit(f"✗ Tập {a.split} rỗng: không có sample để retrieve. Kiểm tra --test-dir / --test ở bước D2.")
    kb = read_jsonl(F_KNOWLEDGE)
    gold = {r["sample_id"]: r["labels"] for r in samples}

    all_results, metrics = [], {}
    for qt in QUERY_TYPES:
        backend = TfidfBackend() if a.backend == "tfidf" else SbertBackend(a.model)
        res = retrieve(samples, kb, qt, a.top_k, backend)
        all_results += res
        metrics[qt] = retrieval_metrics(res, gold)
        print(qt, metrics[qt])

    write_jsonl(F_RETRIEVAL, all_results)
    write_json(OUT / "retrieval_metrics.json", {"backend": a.backend, "split": a.split, "by_query_type": metrics})


if __name__ == "__main__":
    main()

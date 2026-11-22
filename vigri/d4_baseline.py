"""D4 - Baseline học máy cổ điển: TF-IDF + Logistic Regression, học từ các block đã gán nhãn.

Hai tầng:
  A. Nhị phân: block có nói về môi trường không (p_env) -> bộ lọc trước khi gọi LLM.
  B. Đa nhãn: disclosure nào (one-vs-rest), học trên các block có mã GRI.
     Điểm của tầng B được dùng để bổ sung candidate cho LLM (d5_classify.fuse_candidates).
"""
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer


def text_of(r):
    return f"{r['section_title']} {r['subsection_title']} . {r['target_text']}"


class Features:
    """TF-IDF từ + ký tự. float32 và giới hạn số đặc trưng để vừa RAM máy laptop (khi Ollama chạy cùng lúc)."""
    def fit(self, texts):
        self.vecs = [TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     max_features=60_000, dtype=np.float32),
                     TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                     max_features=80_000, dtype=np.float32)]
        return hstack([v.fit_transform(texts) for v in self.vecs]).tocsr()

    def transform(self, texts):
        return hstack([v.transform(texts) for v in self.vecs]).tocsr()


def fit_baseline(records, min_count=2):
    """Huấn luyện tầng A (môi trường?) và tầng B (disclosure, one-vs-rest). Trả về dict model."""
    fa = Features()
    Xa = fa.fit([text_of(r) for r in records])
    clf_a = LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000).fit(
        Xa, [int(r["is_environmental"]) for r in records])
    env_recs = [r for r in records if r["labels"]]
    counts = Counter(l for r in env_recs for l in r["labels"])
    classes = sorted(l for l, c in counts.items() if c >= min_count)
    mlb = MultiLabelBinarizer(classes=classes)
    Y = mlb.fit_transform([[l for l in r["labels"] if l in classes] for r in env_recs])
    fb = Features()
    Xb = fb.fit([text_of(r) for r in env_recs])
    clf_b = OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)).fit(Xb, Y)
    return {"fa": fa, "clf_a": clf_a, "fb": fb, "clf_b": clf_b, "classes": classes}


def predict_baseline(model, records, batch=256):
    """Trả về (p_env [n], P [n x n_classes]) cho các record có target_text/section_title/subsection_title."""
    texts = [text_of(r) for r in records]
    if not texts:
        return np.zeros(0), np.zeros((0, len(model["classes"])))
    p_env, P = [], []
    for i in range(0, len(texts), batch):            # theo lô để không cần nhiều RAM một lúc
        chunk = texts[i:i + batch]
        p_env.append(model["clf_a"].predict_proba(model["fa"].transform(chunk))[:, 1])
        P.append(model["clf_b"].predict_proba(model["fb"].transform(chunk)))
    return np.concatenate(p_env), np.vstack(P)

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
from sklearn.preprocessing import MultiLabelBinarizer

CONFIDENCE_WEIGHT = {"HIGH": 1.0, "MEDIUM": 0.65, "LOW": 0.35}


def text_of(r):
    return f"{r['section_title']} {r['subsection_title']} . {r['target_text']}"


def record_weight(r):
    """Trọng số chất lượng: giữ sample review nhưng giảm ảnh hưởng nhãn tạm."""
    conf = r.get("label_confidence") or {}
    if conf:
        return float(np.mean([CONFIDENCE_WEIGHT.get(str(v).upper(), 0.5) for v in conf.values()]))
    if r.get("needs_review"):
        return 0.45
    return 1.0


class WeightedOneVsRest:
    """OvR cho phép trọng số positive riêng theo confidence của từng disclosure."""
    def fit(self, X, Y, records, classes):
        self.estimators_ = []
        for j, code in enumerate(classes):
            weights = np.ones(len(records), dtype=np.float32)
            for i, r in enumerate(records):
                if Y[i, j]:
                    level = (r.get("label_confidence") or {}).get(code)
                    weights[i] = CONFIDENCE_WEIGHT.get(str(level).upper(), record_weight(r))
            clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)
            self.estimators_.append(clf.fit(X, Y[:, j], sample_weight=weights))
        return self

    def predict_proba(self, X):
        return np.column_stack([clf.predict_proba(X)[:, 1] for clf in self.estimators_])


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
        Xa, [int(r["is_environmental"]) for r in records],
        sample_weight=np.asarray([record_weight(r) for r in records]))
    env_recs = [r for r in records if r["labels"]]
    counts = Counter(l for r in env_recs for l in r["labels"])
    classes = sorted(l for l, c in counts.items() if c >= min_count)
    mlb = MultiLabelBinarizer(classes=classes)
    Y = mlb.fit_transform([[l for l in r["labels"] if l in classes] for r in env_recs])
    fb = Features()
    Xb = fb.fit([text_of(r) for r in env_recs])
    clf_b = WeightedOneVsRest().fit(Xb, Y, env_recs, classes)
    return {"fa": fa, "clf_a": clf_a, "fb": fb, "clf_b": clf_b, "classes": classes,
            "training_stats": {"records": len(records), "disclosure_records": len(env_recs)}}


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

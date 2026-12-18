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
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import MultiLabelBinarizer

CONFIDENCE_WEIGHT = {"HIGH": 1.0, "MEDIUM": 0.65, "LOW": 0.35}


def text_of(r):
    # Giữ feature contract của baseline đã benchmark. Context trước/sau chỉ đưa vào LLM
    # với ranh giới rõ; không trộn vào TF-IDF để tránh lây nhãn từ block kề.
    return f"{r.get('section_title', '')} {r.get('subsection_title', '')} . {r.get('target_text', '')}"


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
    def fit(self, X, Y, records, classes, estimator="logreg", logreg_c=4.0):
        self.estimators_ = []
        for j, code in enumerate(classes):
            weights = np.ones(len(records), dtype=np.float32)
            for i, r in enumerate(records):
                if Y[i, j]:
                    level = (r.get("label_confidence") or {}).get(code)
                    weights[i] = CONFIDENCE_WEIGHT.get(str(level).upper(), record_weight(r))
                elif code in (r.get("hard_negative_labels") or []):
                    weights[i] = 1.5  # chỉ từ REJECT đã có reviewer, không sinh tự động
            clf = make_binary_classifier(estimator, logreg_c=logreg_c)
            self.estimators_.append(clf.fit(X, Y[:, j], sample_weight=weights))
        return self

    def predict_proba(self, X):
        return np.column_stack([clf.predict_proba(X)[:, 1] for clf in self.estimators_])


class Features:
    """TF-IDF từ + ký tự. float32 và giới hạn số đặc trưng để vừa RAM máy laptop (khi Ollama chạy cùng lúc)."""
    MODES = {"word", "char", "word_char"}

    def __init__(self, mode="word_char"):
        if mode not in self.MODES:
            raise ValueError(f"feature_mode không hỗ trợ: {mode}")
        self.mode = mode

    def _vectorizers(self):
        vecs = {
            "word": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                    sublinear_tf=True, max_features=60_000, dtype=np.float32),
            "char": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                    sublinear_tf=True, max_features=80_000, dtype=np.float32),
        }
        return ([vecs["word"], vecs["char"]] if self.mode == "word_char" else [vecs[self.mode]])

    def fit(self, texts):
        self.vecs = self._vectorizers()
        return hstack([v.fit_transform(texts) for v in self.vecs]).tocsr()

    def transform(self, texts):
        return hstack([v.transform(texts) for v in self.vecs]).tocsr()


def make_binary_classifier(estimator="logreg", logreg_c=4.0):
    if estimator == "sgd":
        return SGDClassifier(loss="log_loss", alpha=1e-5, class_weight="balanced",
                             max_iter=1000, tol=1e-3, average=True, random_state=42)
    if estimator != "logreg":
        raise ValueError(f"estimator không hỗ trợ: {estimator}")
    return LogisticRegression(C=float(logreg_c), class_weight="balanced", max_iter=3000)


class ProbabilityCalibrator:
    """Platt scaling an toàn trên logit của score; không fit nếu support không đủ."""
    def __init__(self, min_positive=8, min_negative=20):
        self.min_positive = min_positive
        self.min_negative = min_negative
        self.model = None

    def fit(self, probabilities, y):
        p = np.asarray(probabilities, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=int).reshape(-1)
        if int(y.sum()) < self.min_positive or int((1 - y).sum()) < self.min_negative:
            return self
        logits = np.log(np.clip(p, 1e-5, 1 - 1e-5) / np.clip(1 - p, 1e-5, 1 - 1e-5)).reshape(-1, 1)
        self.model = LogisticRegression(C=1.0, max_iter=1000).fit(logits, y)
        return self

    def transform(self, probabilities):
        p = np.asarray(probabilities, dtype=float)
        if self.model is None:
            return p
        shape = p.shape
        logits = np.log(np.clip(p, 1e-5, 1 - 1e-5) / np.clip(1 - p, 1e-5, 1 - 1e-5)).reshape(-1, 1)
        return self.model.predict_proba(logits)[:, 1].reshape(shape)

    @property
    def fitted(self):
        return self.model is not None


def fit_baseline(records, min_count=2, include_env_hard_negatives=False, hierarchical=False,
                 estimator="logreg", logreg_c=4.0, feature_mode="word_char"):
    """Huấn luyện ENV và disclosure; hỗ trợ ablation phân cấp/hard-negative.

    Production mặc định chỉ dùng positive disclosure đã gán. Không tự coi mọi block ENV
    là hard negative vì audit cho thấy gold policy còn mâu thuẫn. Hai tùy chọn thử nghiệm
    chỉ nên bật sau khi hard-negative queue đã được chuyên gia adjudicate.
    """
    fa = Features(feature_mode)
    Xa = fa.fit([text_of(r) for r in records])
    clf_a = make_binary_classifier(estimator, logreg_c=logreg_c).fit(
        Xa, [int(r["is_environmental"]) for r in records],
        sample_weight=np.asarray([record_weight(r) for r in records]))
    env_recs = ([r for r in records if r["is_environmental"] or r["labels"]]
                if include_env_hard_negatives else
                [r for r in records if r["labels"] or r.get("hard_negative_labels")])
    counts = Counter(l for r in env_recs for l in r["labels"])
    classes = sorted(l for l, c in counts.items() if c >= min_count)
    mlb = MultiLabelBinarizer(classes=classes)
    Y = mlb.fit_transform([[l for l in r["labels"] if l in classes] for r in env_recs])
    fb = Features(feature_mode)
    Xb = fb.fit([text_of(r) for r in env_recs])
    clf_b = WeightedOneVsRest().fit(Xb, Y, env_recs, classes, estimator, logreg_c)
    standards = sorted({c.split("-")[0] for c in classes})
    clf_std = None
    if hierarchical:
        std_mlb = MultiLabelBinarizer(classes=standards)
        Y_std = std_mlb.fit_transform([
            sorted({l.split("-")[0] for l in r["labels"] if l in classes}) for r in env_recs
        ])
        clf_std = WeightedOneVsRest().fit(Xb, Y_std, env_recs, standards, estimator, logreg_c)
    return {"fa": fa, "clf_a": clf_a, "fb": fb, "clf_b": clf_b,
            "clf_std": clf_std, "classes": classes, "standards": standards,
            "hierarchical": hierarchical, "include_env_hard_negatives": include_env_hard_negatives,
            "estimator": estimator, "logreg_c": float(logreg_c), "feature_mode": feature_mode,
            "calibration": None,
            "training_stats": {"records": len(records),
                               "environmental_training_records": len(env_recs),
                               "disclosure_records": sum(bool(r["labels"]) for r in env_recs),
                               "environmental_hard_negatives": sum(not r["labels"] for r in env_recs)}}


def _predict_raw(model, records, batch=256):
    texts = [text_of(r) for r in records]
    if not texts:
        return np.zeros(0), np.zeros((0, len(model["classes"])))
    p_env, P = [], []
    std_index = {s: i for i, s in enumerate(model["standards"])}
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        Xa = model["fa"].transform(chunk)
        Xb = model["fb"].transform(chunk)
        p_env.append(model["clf_a"].predict_proba(Xa)[:, 1])
        raw = model["clf_b"].predict_proba(Xb)
        if model.get("hierarchical"):
            p_std = model["clf_std"].predict_proba(Xb)
            gates = np.column_stack([p_std[:, std_index[c.split("-")[0]]] for c in model["classes"]])
            raw = np.minimum(raw, gates)  # mã con không được tự tin hơn nhánh cha
        P.append(raw)
    return np.concatenate(p_env), np.vstack(P)


def fit_calibration(model, records, min_positive=8):
    """Fit calibration trên company-held-out calibration split, không đổi classifier."""
    p_env, P = _predict_raw(model, records)
    env_y = np.asarray([bool(r["is_environmental"]) for r in records], dtype=int)
    env_cal = ProbabilityCalibrator(min_positive=20, min_negative=20).fit(p_env, env_y)
    env_idx = np.where(env_y)[0]
    mlb = MultiLabelBinarizer(classes=model["classes"]); mlb.fit([model["classes"]])
    Y = mlb.transform([[l for l in records[i]["labels"] if l in model["classes"]] for i in env_idx])
    label_calibrators = []
    for j in range(len(model["classes"])):
        label_calibrators.append(
            ProbabilityCalibrator(min_positive=min_positive, min_negative=20).fit(P[env_idx, j], Y[:, j])
        )
    model["calibration"] = {"environment": env_cal, "labels": label_calibrators,
                            "records": len(records),
                            "fitted_labels": [c for c, cal in zip(model["classes"], label_calibrators) if cal.fitted]}
    return model


def predict_baseline(model, records, batch=256, calibrated=False, calibrate_labels=False):
    """Trả về (p_env [n], P [n x n_classes]) cho các record có target_text/section_title/subsection_title."""
    p_env, P = _predict_raw(model, records, batch)
    calibration = model.get("calibration") if calibrated else None
    if calibration:
        p_env = calibration["environment"].transform(p_env)
        # Disclosure calibration chạy shadow cho đến khi chứng minh không làm giảm F1/exact-match.
        if calibrate_labels:
            P = np.column_stack([cal.transform(P[:, j]) for j, cal in enumerate(calibration["labels"])])
    return p_env, P

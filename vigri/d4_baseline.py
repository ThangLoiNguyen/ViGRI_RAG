"""D4 - Baseline học máy cổ điển: TF-IDF + Logistic Regression.

Hai tầng (mục 3 của tài liệu):
  A. Nhị phân: đoạn có nói về môi trường không -> dùng làm bộ lọc trước khi gọi LLM.
  B. Đa nhãn: disclosure nào (one-vs-rest), train trên mẫu môi trường của TRAIN.

Train trên TRAIN (công ty train + dữ liệu tăng cường), dự đoán trên TEST (công ty chưa thấy, mục 15).
Kết quả dùng để so sánh với RAG + LLM.

Dùng:
  python -m vigri.d4_baseline
"""
import argparse
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from vigri.common import F_TEST, F_TRAIN, OUT, read_jsonl, write_json, write_jsonl
from vigri.evaluate import multilabel_scores, prf

F_BASELINE = OUT / "baseline_predictions.jsonl"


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


def fit_baseline(train, min_count=2):
    """Huấn luyện tầng A (môi trường?) và tầng B (disclosure, one-vs-rest). Trả về dict model."""
    fa = Features()
    Xa = fa.fit([text_of(r) for r in train])
    clf_a = LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000).fit(
        Xa, [int(r["is_environmental"]) for r in train])
    env_train = [r for r in train if r["labels"]]
    counts = Counter(l for r in env_train for l in r["labels"])
    classes = sorted(l for l, c in counts.items() if c >= min_count)
    mlb = MultiLabelBinarizer(classes=classes)
    Y = mlb.fit_transform([[l for l in r["labels"] if l in classes] for r in env_train])
    fb = Features()
    Xb = fb.fit([text_of(r) for r in env_train])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-threshold", type=float, default=0.5)
    ap.add_argument("--label-threshold", type=float, default=0.3)
    ap.add_argument("--min-count", type=int, default=2)
    a = ap.parse_args()

    train, test = read_jsonl(F_TRAIN), read_jsonl(F_TEST)
    if not train:
        F_BASELINE.unlink(missing_ok=True)  # tránh dùng nhầm kết quả cũ
        print("⚠ TRAIN rỗng -> bỏ qua baseline. Cần chỉ định công ty train (--train TNG STK) "
              "hoặc dùng --augment.")
        return

    model = fit_baseline(train, a.min_count)
    p_env, P = predict_baseline(model, test)
    classes = model["classes"]

    preds = []
    for r, pe, row in zip(test, p_env, P):
        is_env = pe >= a.env_threshold
        labs = [(c, float(s)) for c, s in zip(classes, row) if s >= a.label_threshold]
        if is_env and not labs:
            i = int(np.argmax(row))
            labs = [(classes[i], float(row[i]))]
        preds.append({
            "sample_id": r["sample_id"], "document_id": r["document_id"],
            "p_env": round(float(pe), 4), "pred_is_environmental": bool(is_env),
            "label_scores": {c: round(float(s), 4) for c, s in zip(classes, row)},
            "predicted_labels": [c for c, _ in sorted(labs, key=lambda x: -x[1])] if is_env else [],
        })
    write_jsonl(F_BASELINE, preds)

    gold = {r["sample_id"]: r for r in test}
    env = [(gold[p["sample_id"]]["is_environmental"], p["pred_is_environmental"]) for p in preds]
    tp = sum(g and p for g, p in env)
    fp = sum(p and not g for g, p in env)
    fn = sum(g and not p for g, p in env)
    disc, _ = multilabel_scores([(set(gold[p["sample_id"]]["labels"]), set(p["predicted_labels"])) for p in preds])
    std, _ = multilabel_scores([({l.split("-")[0] for l in gold[p["sample_id"]]["labels"]},
                                 {l.split("-")[0] for l in p["predicted_labels"]}) for p in preds])
    # Recall tầng A ở các ngưỡng thấp: dùng để chọn ngưỡng lọc trước khi gọi LLM
    env_recall_at = {}
    for t in [0.3, 0.5, 0.7, 0.8, 0.9]:
        kept = [(g, pe) for (g, _), pe in zip(env, p_env)]
        env_recall_at[str(t)] = {
            "recall": round(float(sum(g and pe >= t for g, pe in kept) / max(sum(g for g, _ in kept), 1)), 4),
            "kept_ratio": round(float(sum(pe >= t for _, pe in kept) / len(kept)), 4)}
    metrics = {
        "n_train": len(train), "n_train_env_labeled": sum(bool(r["labels"]) for r in train), "n_test": len(test),
        "classes": classes,
        "environmental_detection": dict(zip(["P", "R", "F1"], prf(tp, fp, fn))),
        "env_recall_at_threshold": env_recall_at,
        "classification_disclosure": disc,
        "classification_standard": std,
    }
    write_json(OUT / "baseline_metrics.json", metrics)
    for k in ["environmental_detection", "env_recall_at_threshold", "classification_disclosure",
              "classification_standard"]:
        print(f"{k}: {metrics[k]}")


if __name__ == "__main__":
    main()

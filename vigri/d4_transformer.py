"""D4 - Baseline transformer: fine-tune PhoBERT / XLM-R cho phân loại đa nhãn GRI (chạy trên GPU).

Một model, nhiều đầu ra sigmoid: nhãn "ENV" (is_environmental) + từng disclosure có trong TRAIN.
Train trên TRAIN, dự đoán TEST (công ty chưa thấy, mục 15). Đầu ra cùng định dạng với d4_baseline
để so sánh trong evaluate/d5_report.

Cấu hình gợi ý cho RTX 4050 (6GB VRAM): max_len 256, batch 8, fp16, 5-8 epoch.
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  pip install transformers

Dùng:
  python -m vigri.d4_transformer --model vinai/phobert-base-v2
  python -m vigri.d4_transformer --model xlm-roberta-base --epochs 8
"""
import argparse
import random
from collections import Counter

import numpy as np

from vigri.common import F_TEST, F_TRAIN, OUT, read_jsonl, write_json, write_jsonl
from vigri.evaluate import multilabel_scores, prf

ENV = "ENV"


def text_of(r):
    return f"{r['section_title']} . {r['target_text']}"


def main():
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vinai/phobert-base-v2")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--env-threshold", type=float, default=0.5)
    ap.add_argument("--label-threshold", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Thiết bị:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    train, test = read_jsonl(F_TRAIN), read_jsonl(F_TEST)
    counts = Counter(l for r in train for l in r["labels"])
    classes = [ENV] + sorted(l for l, c in counts.items() if c >= a.min_count)
    idx = {c: i for i, c in enumerate(classes)}

    def targets(r):
        y = np.zeros(len(classes), dtype=np.float32)
        y[0] = float(r["is_environmental"])
        for l in r["labels"]:
            if l in idx:
                y[idx[l]] = 1.0
        return y

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(classes), problem_type="multi_label_classification").to(device)

    def collate(batch):
        enc = tok([text_of(r) for r in batch], truncation=True, max_length=a.max_len, padding=True,
                  return_tensors="pt")
        enc["labels"] = torch.tensor(np.stack([targets(r) for r in batch]))
        return enc

    # Trọng số dương cho nhãn hiếm (dữ liệu lệch)
    Y = np.stack([targets(r) for r in train])
    pos = Y.sum(0)
    pos_weight = torch.tensor(np.clip((len(Y) - pos) / np.maximum(pos, 1), 1, 30), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    dl = DataLoader(train, batch_size=a.batch, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = len(dl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    model.train()
    for ep in range(a.epochs):
        total = 0.0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"epoch {ep + 1}/{a.epochs} loss {total / len(dl):.4f}")

    model.eval()
    probs = []
    with torch.no_grad():
        for batch in DataLoader(test, batch_size=32, collate_fn=collate):
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                probs.append(torch.sigmoid(model(**batch).logits.float()).cpu().numpy())
    P = np.concatenate(probs)

    name = a.model.split("/")[-1]
    preds = []
    for r, row in zip(test, P):
        is_env = row[0] >= a.env_threshold
        labs = sorted([(c, float(s)) for c, s in zip(classes[1:], row[1:]) if s >= a.label_threshold],
                      key=lambda x: -x[1])
        preds.append({"sample_id": r["sample_id"], "document_id": r["document_id"], "p_env": round(float(row[0]), 4),
                      "pred_is_environmental": bool(is_env),
                      "predicted_labels": [c for c, _ in labs] if is_env else []})
    write_jsonl(OUT / f"transformer_{name}_predictions.jsonl", preds)

    gold = {r["sample_id"]: r for r in test}
    env = [(gold[p["sample_id"]]["is_environmental"], p["pred_is_environmental"]) for p in preds]
    disc, _ = multilabel_scores([(set(gold[p["sample_id"]]["labels"]), set(p["predicted_labels"])) for p in preds])
    std, _ = multilabel_scores([({l.split("-")[0] for l in gold[p["sample_id"]]["labels"]},
                                 {l.split("-")[0] for l in p["predicted_labels"]}) for p in preds])
    metrics = {
        "model": a.model, "n_train": len(train), "n_test": len(test), "classes": classes,
        "environmental_detection": dict(zip(["P", "R", "F1"], prf(sum(g and p for g, p in env),
                                                                  sum(p and not g for g, p in env),
                                                                  sum(g and not p for g, p in env)))),
        "classification_disclosure": disc, "classification_standard": std,
    }
    write_json(OUT / f"transformer_{name}_metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()

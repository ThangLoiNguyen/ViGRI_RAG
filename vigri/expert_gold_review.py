"""Kiểm duyệt Gold Audit có provenance, checkpoint và chính sách bảo thủ.

CSV nguồn luôn chỉ đọc. Kết quả AI-assisted được ghi sang CSV khác; chỉ REJECT
khi bộ duyệt ngữ nghĩa trả mức chắc chắn cao. Đây là bước tiền kiểm, không giả
mạo chữ ký chuyên gia GRI và không tự động sửa ``samples.jsonl.gz``.
"""
import argparse
import csv
import hashlib
import json
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from vigri.common import ROOT
from vigri.gold_audit import read_queue, validate_adjudications


DECISION_MAP = {"A": "ACCEPT", "R": "REJECT", "U": "UNCERTAIN"}
REASON_VI = {
    "MATCH": "target có bằng chứng phù hợp trực tiếp với disclosure",
    "WRONG_CODE": "nội dung thuộc chủ đề hoặc disclosure khác",
    "INSUFFICIENT": "target chưa đủ bằng chứng đặc thù cho disclosure",
    "TABLE_FRAGMENT": "mảnh bảng/OCR cần thêm ngữ cảnh để kết luận",
    "CONTEXT_ONLY": "tín hiệu phù hợp chỉ nằm ở ngữ cảnh, không nằm trong target",
}
REASON_LETTER = {"M": "MATCH", "W": "WRONG_CODE", "I": "INSUFFICIENT",
                 "T": "TABLE_FRAGMENT", "C": "CONTEXT_ONLY"}
OUTPUT_FIELDS = ["review_method", "review_confidence", "review_reason_code"]


def _stable_fraction(*parts):
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def choose_semantic_review(rows, accept_sample=0.20):
    """Duyệt toàn bộ cảnh báo và mẫu phân tầng, tái lập được, của candidate tốt."""
    chosen = set()
    by_code = defaultdict(list)
    for row in rows:
        key = (row["sample_id"], row["gri_code"])
        if row["audit_status"] != "ACCEPT_CANDIDATE":
            chosen.add(key)
        else:
            by_code[row["gri_code"]].append(row)
    for code, subset in by_code.items():
        ranked = sorted(subset, key=lambda r: _stable_fraction(r["sample_id"], code))
        count = min(len(ranked), max(1, round(len(ranked) * accept_sample))) if accept_sample else 0
        chosen.update((r["sample_id"], code) for r in ranked[:count])
    return chosen


def load_cards(path):
    cards = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {card["gri_code"]: card for card in cards}


def review_item(row, card, item_id):
    return {
        "id": item_id,
        "code": row["gri_code"],
        "title": card.get("title_vi", ""),
        "definition": card.get("description", ""),
        "requirements": card.get("reporting_requirements", [])[:4],
        "exclusions": card.get("exclusion_notes", [])[:3],
        "target": row.get("target_text", "")[:1400],
        "section_context": " | ".join(filter(None, [row.get("section_title", ""),
                                                       row.get("subsection_title", "")]))[:300],
        "previous_context": row.get("previous_text", "")[:180],
        "next_context": row.get("next_text", "")[:180],
    }


def response_schema():
    # Mỗi chuỗi chỉ 3 ký tự để giảm thời gian sinh nhưng vẫn được validate chặt:
    # decision + confidence + reason, ví dụ AHM = ACCEPT/HIGH/MATCH.
    values = [d + c + k for d in "ARU" for c in "HML" for k in REASON_LETTER]
    return {"type": "object", "properties": {
        "r": {"type": "array", "items": {"type": "string", "enum": values}}
    }, "required": ["r"]}


def call_ollama(items, model, url, timeout=300):
    policy = (
        "Bạn là bộ duyệt nhãn GRI môi trường ở cấp block. Quyết định dựa trên TARGET; "
        "context chỉ giúp hiểu mảnh bảng, không thay thế bằng chứng. A khi target tự nó là "
        "bằng chứng đúng disclosure (có thể là một phần hợp lệ của công bố); R khi sai mã, "
        "chỉ nói chủ đề chung, hoặc đúng ghi chú loại trừ; U khi OCR/mảnh bảng/thiếu phạm vi "
        "khiến chưa thể chắc chắn. Một dòng bảng có số liệu và đơn vị phù hợp có thể là evidence. "
        "Không suy diễn dữ liệu không có. Trả mảng r đúng thứ tự INPUT, "
        "mỗi phần tử đúng 3 ký tự: ký tự 1 A/R/U; ký tự 2 H/M/L; ký tự 3 "
        "M=match,W=wrong-code,I=insufficient,T=table-fragment,C=context-only. INPUT="
    )
    # Batch được gom theo disclosure: chỉ gửi định nghĩa một lần để giảm prompt và
    # tránh mô hình lẫn tiêu chí giữa các mã gần nhau.
    shared = {k: items[0][k] for k in ("code", "title", "definition", "requirements", "exclusions")}
    blocks = [{k: item[k] for k in ("id", "target", "section_context",
                                     "previous_context", "next_context")} for item in items]
    model_input = {"standard": shared, "blocks": blocks}
    payload = {
        "model": model, "stream": False, "format": response_schema(), "think": False,
        "keep_alive": "15m", "options": {"temperature": 0, "seed": 42, "num_predict": 400},
        "messages": [{"role": "user", "content": policy + json.dumps(model_input, ensure_ascii=False)}],
    }
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        outer = json.load(response)
    parsed = json.loads(outer["message"]["content"])
    results = parsed.get("r", [])
    if len(results) != len(items):
        raise ValueError(f"Ollama trả số kết quả sai: expected={len(items)}, got={len(results)}")
    by_id = {}
    for item, compact in zip(items, results):
        if len(compact) != 3 or compact[2] not in REASON_LETTER:
            raise ValueError(f"Kết quả compact không hợp lệ: {compact!r}")
        by_id[str(item["id"])] = {"d": compact[0], "c": compact[1],
                                  "k": REASON_LETTER[compact[2]]}
    return by_id


def conservative_decision(raw):
    """Không tạo hard-negative từ nhận định REJECT chưa đạt confidence HIGH."""
    decision = DECISION_MAP.get(raw.get("d"), "UNCERTAIN")
    confidence = {"H": "HIGH", "M": "MEDIUM", "L": "LOW"}.get(raw.get("c"), "LOW")
    reason_code = raw.get("k") if raw.get("k") in REASON_VI else "INSUFFICIENT"
    if decision == "REJECT" and confidence != "HIGH":
        decision = "UNCERTAIN"
    if decision == "ACCEPT" and confidence == "LOW":
        decision = "UNCERTAIN"
    return decision, confidence, reason_code


def load_checkpoint(path):
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {tuple(key.split("\u241f", 1)): value for key, value in data.items()}


def save_checkpoint(path, decisions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serial = {"\u241f".join(key): value for key, value in decisions.items()}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="AI-assisted expert review cho Gold Audit")
    parser.add_argument("--input", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_QUEUE.csv"))
    parser.add_argument("--output", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_AI_REVIEW.csv"))
    parser.add_argument("--report", default=str(ROOT / "reports" / "gold_audit_ai_review.json"))
    parser.add_argument("--checkpoint", default=str(ROOT / "data" / "qa" / ".gold_audit_ai_checkpoint.json"))
    parser.add_argument("--standards", default=str(ROOT / "kb" / "gri_env_standards.json"))
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--url", default="http://127.0.0.1:11434/api/chat")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accept-sample", type=float, default=0.20)
    parser.add_argument("--redo-codes", default="",
                        help="Danh sách mã phân cách dấu phẩy cần duyệt lại, ví dụ 'GRI 302-3,GRI 303-4'")
    parser.add_argument("--overrides", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_OVERRIDES.csv"))
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    if source == output:
        raise SystemExit("Từ chối ghi đè Gold Audit nguồn; hãy chọn --output khác")
    rows, cards = read_queue(source), load_cards(args.standards)
    selected = choose_semantic_review(rows, args.accept_sample)
    decisions = load_checkpoint(args.checkpoint)
    redo_codes = {code.strip() for code in args.redo_codes.split(",") if code.strip()}
    if redo_codes:
        decisions = {key: value for key, value in decisions.items() if key[1] not in redo_codes}
        save_checkpoint(args.checkpoint, decisions)
    overrides = {}
    override_path = Path(args.overrides)
    if override_path.exists():
        with override_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for override in csv.DictReader(handle):
                overrides[(override["sample_id"], override["gri_code"])] = override
    pending = [r for r in rows if (r["sample_id"], r["gri_code"]) in selected
               and (r["sample_id"], r["gri_code"]) not in decisions]
    pending.sort(key=lambda r: (r["gri_code"], r["sample_id"]))
    started = time.time()
    processed = 0
    by_code = defaultdict(list)
    for row in pending:
        by_code[row["gri_code"]].append(row)
    for code in sorted(by_code):
      code_rows = by_code[code]
      for offset in range(0, len(code_rows), args.batch_size):
        batch = code_rows[offset:offset + args.batch_size]
        items = [review_item(row, cards.get(row["gri_code"], {}), str(i)) for i, row in enumerate(batch)]
        try:
            raw = call_ollama(items, args.model, args.url)
            for i, row in enumerate(batch):
                decision, confidence, reason_code = conservative_decision(raw[str(i)])
                # REJECT cần đồng thuận giữa cảnh báo rule-conflict và semantic review.
                # Candidate đã qua rule/evidence hoặc chỉ thiếu provenance không bị biến
                # thành hard-negative chỉ bởi một lượt LLM.
                if decision == "REJECT" and row["audit_status"] != "REVIEW_RULE_CONFLICT":
                    decision = "UNCERTAIN"
                # Mô hình nhỏ chỉ làm semantic triage, không đủ thẩm quyền tạo hard-negative.
                if decision == "REJECT" and args.model != "qwen3:8b":
                    decision = "UNCERTAIN"
                decisions[(row["sample_id"], row["gri_code"])] = {
                    "adjudication": decision, "review_confidence": confidence,
                    "review_reason_code": reason_code, "model": args.model,
                }
        except Exception as error:
            # Không biến lỗi kỹ thuật thành quyết định gold.
            for row in batch:
                decisions[(row["sample_id"], row["gri_code"])] = {
                    "adjudication": "UNCERTAIN", "review_confidence": "LOW",
                    "review_reason_code": "INSUFFICIENT", "error": type(error).__name__,
                    "model": args.model,
                }
        save_checkpoint(args.checkpoint, decisions)
        processed += len(batch)
        print(f"semantic_review {processed}/{len(pending)}; code={code}; "
              f"checkpoint={len(decisions)}/{len(selected)}", flush=True)

    reviewed = []
    for original in rows:
        row = dict(original)
        key = (row["sample_id"], row["gri_code"])
        if key in decisions:
            result = decisions[key]
            review_model = result.get("model", "qwen3:8b")  # checkpoint v1 là 8B
            final_decision = result["adjudication"]
            # Không mô hình nào được hạ candidate khi cả nhãn nguồn, evidence và
            # requirement gate đã đồng thuận; semantic sample chỉ dùng để phát hiện
            # vấn đề và phải qua override có provenance nếu muốn thay đổi gold.
            if row["audit_status"] == "ACCEPT_CANDIDATE":
                final_decision = "ACCEPT"
            row["adjudication"] = final_decision
            technical_error = result.get("error", "")
            row["reviewer"] = ("AI_TECHNICAL_FALLBACK_V1" if technical_error else
                               f"AI_ASSISTED_{review_model.upper().replace(':', '_')}_V1")
            row["review_method"] = ("technical_fail_closed" if technical_error else
                                    "semantic_review_conservative")
            row["review_confidence"] = result["review_confidence"]
            row["review_reason_code"] = result["review_reason_code"]
            row["review_note"] = ((f"Lỗi kỹ thuật {technical_error}; fail-closed, không tạo hard-negative")
                                  if technical_error else
                                  (f"AI-assisted; {REASON_VI[result['review_reason_code']]}; "
                                   f"confidence={result['review_confidence']}"))
        else:
            # Nguồn đã có annotator, evidence hợp lệ và cổng disclosure đồng thuận.
            row["adjudication"] = "ACCEPT"
            row["reviewer"] = "AI_RULE_TRIAGE_V1"
            row["review_method"] = "source_label+valid_evidence+requirement_gate"
            row["review_confidence"] = "HIGH"
            row["review_reason_code"] = "MATCH"
            row["review_note"] = "AI triage: nhãn nguồn, evidence và cổng disclosure đồng thuận"
        if key in overrides:
            override = overrides[key]
            row["adjudication"] = override["adjudication"].strip().upper()
            row["reviewer"] = override["reviewer"].strip()
            row["review_method"] = "expert_override"
            row["review_confidence"] = override.get("review_confidence", "HIGH").strip().upper() or "HIGH"
            row["review_reason_code"] = override.get("review_reason_code", "MATCH").strip().upper() or "MATCH"
            row["review_note"] = override["review_note"].strip()
        for field in OUTPUT_FIELDS:
            row.setdefault(field, "")
        reviewed.append(row)
    validate_adjudications(reviewed)
    write_csv(output, reviewed)

    report = {
        "policy": "ai_assisted_conservative_not_human_signature",
        "source_unchanged": str(source), "output": str(output), "resume_model": args.model,
        "rows": len(reviewed), "semantic_review_rows": len(selected),
        "rule_triage_rows": len(reviewed) - len(selected),
        "decision_counts": dict(Counter(r["adjudication"] for r in reviewed)),
        "confidence_counts": dict(Counter(r["review_confidence"] for r in reviewed)),
        "reviewer_counts": dict(Counter(r["reviewer"] for r in reviewed)),
        "technical_error_counts": dict(Counter(v.get("error") for v in decisions.values() if v.get("error"))),
        "expert_override_rows": len(overrides),
        "decision_by_code": {code: dict(Counter(r["adjudication"] for r in reviewed if r["gri_code"] == code))
                             for code in sorted({r["gri_code"] for r in reviewed})},
        "elapsed_seconds": round(time.time() - started, 2),
        "warning": "AI-assisted review phải được lấy mẫu hậu kiểm trước khi dùng làm gold chính thức.",
    }
    report_path = Path(args.report); report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""D3: xây GRI Knowledge Base (thẻ kiến thức) cho retriever và prompt.

Bốn loại thẻ:
  - standard        (normative): định nghĩa/yêu cầu GRI, từ kb/gri_env_standards.json
  - labeled_example (empirical): block đã gán nhãn có mã GRI
  - hard_negative   : block không phải môi trường nhưng chứa từ khóa của nhãn -> "bẫy"
  - env_general     : block về môi trường nhưng KHÔNG có mã (cam kết, khẳng định chung, kế hoạch)
                      -> dạy LLM quy ước "môi trường chung thì không gán mã". Không đưa vào retriever.
"""
import csv
from collections import defaultdict, deque
from pathlib import Path

from vigri.common import F_RARE_LABEL_QUEUE, is_substring, norm_text

MAX_EXAMPLES = 40       # số thẻ ví dụ tối đa mỗi nhãn (prompt chọn các ví dụ giống đoạn cần gán nhất)
MAX_HARD_NEG = 3
MAX_ENV_GENERAL = 80    # số thẻ "môi trường chung" tối đa

CONF_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}


def _example_rank(r, code):
    return (CONF_RANK.get((r.get("label_confidence") or {}).get(code), 0),
            not bool(r.get("needs_review")), len(r.get("evidence", {}).get(code, [])),
            len(r.get("target_text", "")))


def diverse_examples(records, code, limit=MAX_EXAMPLES):
    """Chọn few-shot theo confidence và round-robin doanh nghiệp, không lấy 40 dòng đầu."""
    by_company, seen = defaultdict(list), set()
    for r in records:
        if code not in r["labels"]:
            continue
        key = norm_text(r["target_text"])
        if not key or key in seen:
            continue
        seen.add(key)
        by_company[r.get("company_id") or r["document_id"]].append(r)
    queues = []
    for company in sorted(by_company):
        ranked = sorted(by_company[company], key=lambda r: _example_rank(r, code), reverse=True)
        queues.append(deque(ranked))
    selected = []
    while queues and len(selected) < limit:
        remaining = []
        for q in queues:
            if q and len(selected) < limit:
                selected.append(q.popleft())
            if q:
                remaining.append(q)
        queues = remaining
    return selected


def standard_cards(standards):
    cards = []
    for s in standards:
        code = s["gri_code"]
        cards.append({
            "knowledge_id": f"{code.replace(' ', '_')}_STANDARD_01",
            "knowledge_type": "standard",
            "gri_code": code,
            "title_en": s["title_en"],
            "title_vi": s["title_vi"],
            "topic": s["topic"],
            "description": s["description"],
            "reporting_requirements": s["reporting_requirements"],
            "inclusion_cues": s["inclusion_cues"],
            "exclusion_notes": s["exclusion_notes"],
            "version": s["version"],
            "library_status": s.get("library_status", ""),
            "library_anti_confusion_note": s.get("library_anti_confusion_note", ""),
            "guidance_scope": s.get("guidance_scope", ""),
            "library_source_url": s.get("library_source_url", ""),
            # Diễn giải lại từ chuẩn GRI chính thức, không phải trích nguyên văn
            "source_type": "project_gri_library_summary",
        })
    return cards


def adjudicated_hard_negative_cards(records, queue_path=F_RARE_LABEL_QUEUE):
    """Load expert-rejected code candidates from the train-only adjudication queue.

    The queue supplies examples of what was reviewed and explicitly rejected;
    it never creates positive labels. Every row must match a canonical training
    block and the rejected code must be absent from that block's labels.
    """
    queue_path = Path(queue_path)
    if not queue_path.exists():
        return []
    by_id = {str(r.get("sample_id")): r for r in records}
    cards = []
    seen = set()
    with queue_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("review_status", "").strip().upper() != "REJECTED":
                continue
            if row.get("source_split", "").strip().lower() != "train":
                continue
            code, sid = row.get("gri_code_candidate", "").strip(), row.get("sample_id", "").strip()
            record = by_id.get(sid)
            if not code or record is None:
                continue
            if norm_text(row.get("target_text", "")) != norm_text(record.get("target_text", "")):
                raise ValueError(f"Adjudication queue text mismatch for {sid} / {code}")
            if code in record.get("labels", []):
                raise ValueError(f"Rejected code is present in canonical labels for {sid} / {code}")
            key = (sid, code)
            if key in seen:
                continue
            seen.add(key)
            cards.append({
                "knowledge_id": f"{code.replace(' ', '_')}_EXPERT_REJECT_{len(cards) + 1:03d}",
                "knowledge_type": "hard_negative",
                "example_id": sid,
                "gri_code": code,
                "text": record["target_text"],
                "label": record.get("labels", []),
                "adjudication_reason": row.get("reason", "").strip(),
                "source_type": "expert_adjudication",
                "decision": "REJECT",
            })
    return cards


def build_cards(standards, records):
    """Dựng toàn bộ thẻ KB: thẻ chuẩn GRI + thẻ thực nghiệm lấy từ `records` (block đã gán nhãn).
    label_excel truyền vào mọi block đã gán, trừ các block của chính file đang gán nhãn."""
    cards = standard_cards(standards)

    seen = set()
    observed = sorted({code for r in records for code in r["labels"]})
    for code in observed:
        for i, r in enumerate(diverse_examples(records, code), 1):
            seen.add((code, norm_text(r["target_text"])))
            cards.append({
                "knowledge_id": f"{code.replace(' ', '_')}_EXAMPLE_{i:02d}",
                "knowledge_type": "labeled_example",
                "example_id": r["sample_id"],
                "gri_code": code,
                "text": r["target_text"],
                "label": r["labels"],
                "evidence": [s for s in r["evidence"].get(code, []) if is_substring(s, r["target_text"])],
                "confidence": (r.get("label_confidence") or {}).get(code),
                "needs_review": bool(r.get("needs_review")),
                "company_id": r.get("company_id"),
                "source_type": "team_annotation",
            })

    # Hard negatives: block không phải môi trường nhưng chứa inclusion cue của nhãn
    neg_count = defaultdict(int)
    cues = [(s["gri_code"], [norm_text(c) for c in s["inclusion_cues"]]) for s in standards]
    for r in records:
        if r["is_environmental"]:
            continue
        t = norm_text(r["target_text"])
        for code, code_cues in cues:
            if neg_count[code] < MAX_HARD_NEG and any(c in t for c in code_cues):
                neg_count[code] += 1
                cards.append({
                    "knowledge_id": f"{code.replace(' ', '_')}_HARDNEG_{neg_count[code]:02d}",
                    "knowledge_type": "hard_negative",
                    "example_id": r["sample_id"],
                    "gri_code": code,
                    "text": r["target_text"],
                    "label": [],
                    "source_type": "team_annotation",
                })
                break

    cards.extend(adjudicated_hard_negative_cards(records))

    # Môi trường chung: is_environmental = TRUE nhưng không có mã disclosure (quy ước gán nhãn của nhóm)
    n_general = 0
    for r in records:
        if n_general >= MAX_ENV_GENERAL:
            break
        if not r["is_environmental"] or r["labels"] or len(r["target_text"]) < 40 \
                or ("ENV", norm_text(r["target_text"])) in seen:
            continue
        seen.add(("ENV", norm_text(r["target_text"])))
        n_general += 1
        cards.append({
            "knowledge_id": f"ENV_GENERAL_{n_general:03d}",
            "knowledge_type": "env_general",
            "example_id": r["sample_id"],
            "gri_code": None,
            "text": r["target_text"],
            "label": [],
            "evidence": r["evidence"].get("ENV", []),
            "source_type": "team_annotation",
        })

    return cards

"""Sinh dữ liệu tăng cường cho các nhãn GRI ít mẫu (theo hướng dẫn của giảng viên).

- Với mỗi disclosure có ít hơn --target mẫu thật trong TRAIN, nhờ LLM viết thêm các đoạn 3-5 câu
  mô phỏng văn phong báo cáo thường niên Việt Nam, ở nhiều ngành khác nhau.
- Sinh thêm mẫu âm (tài chính, nhân sự, quản trị) và "câu bẫy" quản trị có từ khóa môi trường
  nhưng không công bố disclosure nào (vd. "thành lập nhóm nghiên cứu giảm phát thải CO2").
- Mọi mẫu sinh ra có company_id = "SYN", is_synthetic = true và CHỈ được đưa vào TRAIN (mục 6).
- Kiểm tra: nhãn hợp lệ, evidence ⊆ text; mẫu không đạt bị loại.

Dùng:
  python -m vigri.augment --target 8 --backend claude-cli
  python -m vigri.augment --backend openai --model gpt-4o-mini
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vigri.common import F_STANDARDS, F_TRAIN, OUT, ROOT, is_substring, parse_disclosures, read_jsonl, write_jsonl
from vigri.llm import ManualPending, cached_call, extract_json

SYN_DIR = ROOT / "data" / "synthetic"
F_SYN = SYN_DIR / "synthetic_samples.jsonl"
INDUSTRIES = ["dệt may", "gỗ nội thất", "thép", "thực phẩm - đồ uống", "vật liệu xây dựng", "nhựa - bao bì",
              "điện - năng lượng", "hóa chất - phân bón", "thủy sản", "bất động sản khu công nghiệp"]

POS_PROMPT = """Viết {n} đoạn văn tiếng Việt mô phỏng đoạn trích trong BÁO CÁO THƯỜNG NIÊN của doanh nghiệp niêm yết
Việt Nam, mỗi đoạn 3-5 câu, nội dung CÔNG BỐ thông tin thuộc disclosure sau:

{code} - {title_vi} ({title_en})
Mô tả: {description}
Yêu cầu công bố: {requirements}
Không nhầm với: {exclusions}

Yêu cầu:
- Mỗi đoạn thuộc một ngành khác nhau, lần lượt: {industries}.
- Văn phong trang trọng như báo cáo thật, có số liệu cụ thể hợp lý (năm 2024/2025, đơn vị đo), đa dạng cách diễn đạt.
- KHÔNG ghi mã GRI hay tên chuẩn GRI trong đoạn văn.
- Mỗi đoạn có {code} là nhãn chính. Nếu đoạn văn tự nhiên công bố thêm disclosure khác thì liệt kê thêm vào labels.
- evidence: một cụm chép NGUYÊN VĂN từ đoạn văn chứng minh nhãn chính.

Trả về DUY NHẤT JSON array: [{{"industry": "...", "section_title": "...", "text": "...", "labels": ["{code}", ...], "evidence": "..."}}]"""

NEG_PROMPT = """Viết {n} đoạn văn tiếng Việt mô phỏng đoạn trích trong BÁO CÁO THƯỜNG NIÊN của doanh nghiệp niêm yết
Việt Nam, mỗi đoạn 2-4 câu, thuộc các ngành: {industries}.

Loại đoạn: {kind}

Trả về DUY NHẤT JSON array: [{{"industry": "...", "section_title": "...", "text": "..."}}]"""

NEG_KINDS = {
    "negative": "KHÔNG liên quan môi trường: kết quả kinh doanh, tài chính, cổ tức, nhân sự, đào tạo, quản trị "
                "công ty, Đại hội cổ đông, chiến lược bán hàng.",
    "governance_env": "Có nhắc tới môi trường/ESG nhưng chỉ là kế hoạch, khẩu hiệu, thành lập ban/nhóm, phân công "
                      "trách nhiệm, cam kết chung chung, KHÔNG có số liệu hay kết quả cụ thể. Ví dụ: 'Công ty thành "
                      "lập nhóm nghiên cứu để giảm phát thải khí CO2 trực thuộc Ban điều hành.'",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=8, help="số mẫu mong muốn mỗi disclosure trong TRAIN")
    ap.add_argument("--n-negative", type=int, default=40)
    ap.add_argument("--n-governance", type=int, default=20)
    ap.add_argument("--backend", default="claude-cli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    valid = {s["gri_code"] for s in standards}
    real_train = [r for r in read_jsonl(F_TRAIN) if not r.get("is_synthetic")] if F_TRAIN.exists() else []
    have = Counter(l for r in real_train for l in r["labels"])
    cache = OUT / "augment_cache"

    jobs = []
    for s in standards:
        n = a.target - have[s["gri_code"]]
        if n > 0:
            prompt = POS_PROMPT.format(
                n=n, code=s["gri_code"], title_vi=s["title_vi"], title_en=s["title_en"], description=s["description"],
                requirements="; ".join(s["reporting_requirements"]), exclusions="; ".join(s["exclusion_notes"]) or "-",
                industries=", ".join((INDUSTRIES * 2)[:n]))
            jobs.append(("pos", s["gri_code"], prompt))
    for kind, total in [("negative", a.n_negative), ("governance_env", a.n_governance)]:
        for i in range(0, total, 10):
            ind = ", ".join((INDUSTRIES * 2)[i % 10:i % 10 + 10])
            jobs.append((kind, f"{kind}_{i:03d}", NEG_PROMPT.format(n=min(10, total - i), industries=ind,
                                                                    kind=NEG_KINDS[kind])))

    def run(job):
        kind, key, prompt = job
        try:
            text = cached_call(prompt, cache / f"{key.replace(' ', '_')}.json", a.backend, a.model,
                               prompt_path=cache / f"{key.replace(' ', '_')}.prompt.txt")
            return kind, key, extract_json(text)
        except ManualPending:
            return kind, key, []
        except Exception as e:
            print(f"{key}: lỗi {e}")
            return kind, key, []

    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(run, jobs))

    records, dropped = [], Counter()
    for kind, key, items in results:
        for it in items:
            text = (it.get("text") or "").strip()
            if len(text) < 40:
                dropped["too_short"] += 1
                continue
            if kind == "pos":
                labels = [l for l in parse_disclosures("; ".join(it.get("labels") or [])) if l in valid]
                if key not in labels:
                    labels.insert(0, key)
                ev = it.get("evidence") or ""
                if not is_substring(ev, text):
                    dropped["evidence_not_in_text"] += 1
                    continue
                evidence, env = {key: [ev]}, True
            else:
                labels, evidence, env = [], {}, kind == "governance_env"
            sid = f"SYN_2025_{len(records) + 1:05d}"
            records.append({
                "sample_id": sid, "document_id": f"SYN_2025_{it.get('industry', 'NA')}", "company_id": "SYN",
                "report_year": 2025, "page": 0, "chapter": "", "section_title": it.get("section_title", ""),
                "subsection_title": "", "target_text": text, "is_environmental": env, "labels": labels,
                "labels_standard": sorted({l.split("-")[0] for l in labels}), "evidence": evidence,
                "previous_text": "", "next_text": "", "content_type": "paragraph", "table_part": None,
                "annotations": [{"annotator": f"LLM:{a.backend}:{a.model or 'default'}", "labels": labels}],
                "annotation_status": "synthetic_llm", "needs_review": False, "is_synthetic": True,
                "synthetic_kind": kind, "industry": it.get("industry", ""),
                "source_ref": {"generator": a.backend, "prompt_key": key},
            })

    write_jsonl(F_SYN, records)
    report = {
        "n_records": len(records),
        "by_kind": Counter(r["synthetic_kind"] for r in records),
        "label_counts": Counter(l for r in records for l in r["labels"]).most_common(),
        "dropped": dropped,
        "real_train_label_counts": dict(have),
    }
    (OUT / "augment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(records)} mẫu tổng hợp -> {F_SYN} | {dict(report['by_kind'])} | loại bỏ: {dict(dropped)}")


if __name__ == "__main__":
    main()

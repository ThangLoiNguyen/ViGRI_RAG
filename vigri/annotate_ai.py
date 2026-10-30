"""Gán nhãn hỗ trợ bằng nhiều AI, kết quả ghi vào sheet clone "<sheet>_label".

Theo hướng dẫn của giảng viên:
  - Clone sheet gốc (Blocks hoặc Samples) thành sheet mới "<tên>_label", không sửa sheet gốc.
  - Mỗi AI gán nhãn độc lập; cột bên cạnh ghi sẵn mô tả GRI để người đối chiếu.
  - Các dòng mà AI gán khác nhau được đánh dấu needs_human_review (tô vàng) để người xử lý.
  - Một câu nhắc nhiều chủ đề: AI chọn primary_label là nhãn chiếm ưu thế.

Nếu sheet đã có cột người gán (labels (A00)...) thì giữ nguyên và tính độ đồng thuận AI-người;
nếu chưa có thì tạo cột và điền sẵn nhãn đa số của AI (annotation_status = ai_prefilled).

Dùng:
  python -m vigri.annotate_ai data/raw/ACG_2025_blocks.xlsx --annotators claude-cli:haiku claude-cli:sonnet
  python -m vigri.annotate_ai file.xlsx --annotators openai:gpt-4o-mini anthropic:claude-sonnet-5-5 --limit 100
"""
import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill

from vigri.common import F_STANDARDS, OUT, is_substring, parse_disclosures
from vigri.llm import ManualPending, cached_call, extract_json

HUMAN_COLS = ["is_environmental (A00)", "labels (A00)", "evidence (A00)", "note (A00)"]
BATCH = 20

GUIDE = """Bạn là chuyên gia báo cáo phát triển bền vững theo chuẩn GRI. Gán nhãn từng đoạn trích từ báo cáo
thường niên tiếng Việt với bộ nhãn GRI môi trường 301-308 dưới đây.

Quy tắc:
1. is_environmental = true nếu đoạn nói về môi trường (năng lượng, nước, phát thải, chất thải, đa dạng sinh học,
   vật liệu, tuân thủ môi trường, nhà cung cấp về môi trường). Ngược lại false và labels = [].
2. Chỉ gán disclosure khi đoạn văn thật sự CÔNG BỐ thông tin của disclosure đó (số liệu, kết quả, biện pháp đã làm).
   Kế hoạch, cơ cấu tổ chức, thành lập ban/nhóm, khẩu hiệu chung chung thuộc quản trị -> is_environmental có thể
   true nhưng labels = []. Ví dụ: "Công ty thành lập nhóm nghiên cứu để giảm phát thải CO2" -> labels = [].
3. primary_label: nhãn chiếm ưu thế nhất của đoạn (đoạn nhắc nhiều chủ đề vẫn chọn 1). labels: primary_label và
   các nhãn phụ thật sự có bằng chứng.
4. evidence: chuỗi chép NGUYÊN VĂN từ đoạn văn cho primary_label.

BỘ NHÃN:
{labels}

CÁC ĐOẠN CẦN GÁN (id ::: section ::: text):
{items}

Trả về DUY NHẤT một JSON array, mỗi phần tử:
{{"id": "...", "is_environmental": true|false, "primary_label": "GRI 3xx-y" | null, "labels": ["GRI 3xx-y", ...],
  "evidence": "...", "reason": "ngắn gọn"}}"""


def label_catalog(standards):
    return "\n".join(f"- {s['gri_code']}: {s['title_vi']}. {s['description']}" for s in standards)


def gri_description(codes, by_code):
    return "\n".join(f"{c}: {by_code[c]['title_vi']} - {by_code[c]['description']}" for c in codes if c in by_code)


def annotate(df, id_col, text_col, spec, standards, workers, cache_dir):
    backend, _, model = spec.partition(":")
    catalog = label_catalog(standards)
    valid = {s["gri_code"] for s in standards}
    rows = df.to_dict("records")
    batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    name = spec.replace(":", "_").replace("/", "_")

    def run(i_batch):
        i, batch = i_batch
        items = "\n".join(f"{r[id_col]} ::: {r.get('section_title', '')} > {r.get('subsection_title', '')} ::: "
                          f"{str(r[text_col])[:1500]}" for r in batch)
        prompt = GUIDE.format(labels=catalog, items=items)
        try:
            text = cached_call(prompt, cache_dir / name / f"batch_{i:04d}.json", backend, model or None,
                               prompt_path=cache_dir / name / f"batch_{i:04d}.prompt.txt")
            return {str(o["id"]): o for o in extract_json(text)}
        except ManualPending:
            return {}
        except Exception as e:  # một batch lỗi không làm hỏng cả lượt chạy
            print(f"[{spec}] batch {i} lỗi: {e}")
            return {}

    with ThreadPoolExecutor(workers) as ex:
        merged = {}
        for res in ex.map(run, enumerate(batches)):
            merged.update(res)

    out = []
    for r in rows:
        o = merged.get(str(r[id_col]), {})
        labels = [l for l in parse_disclosures("; ".join(o.get("labels") or [])) if l in valid]
        primary = (parse_disclosures(o.get("primary_label") or "") or [None])[0]
        if primary and primary not in labels:
            labels.insert(0, primary)
        ev = o.get("evidence") or ""
        out.append({
            "done": bool(o),
            "is_env": bool(o.get("is_environmental", False)) if o else None,
            "labels": labels,
            "primary": primary,
            "evidence": ev if ev and is_substring(ev, str(r[text_col])) else "",
            "reason": o.get("reason", ""),
        })
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("excel")
    ap.add_argument("--sheet", default=None, help="mặc định: Blocks nếu có, không thì Samples")
    ap.add_argument("--annotators", nargs="+", default=["claude-cli:haiku", "claude-cli:sonnet"],
                    help="backend:model, vd openai:gpt-4o-mini anthropic:claude-sonnet-5-5 claude-cli:opus manual")
    ap.add_argument("--limit", type=int, default=None, help="chỉ gán n dòng đầu (chạy thử)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="mặc định: <file>_label.xlsx (giữ nguyên file gốc)")
    a = ap.parse_args()

    src = Path(a.excel)
    sheets = pd.ExcelFile(src).sheet_names
    sheet = a.sheet or ("Blocks" if "Blocks" in sheets else "Samples")
    df = pd.read_excel(src, sheet_name=sheet)
    if a.limit:
        df = df.head(a.limit)
    id_col = "block_id" if "block_id" in df else "sample_id"
    text_col = "text" if "text" in df else "target_text"

    standards = json.loads(F_STANDARDS.read_text(encoding="utf-8"))
    by_code = {s["gri_code"]: s for s in standards}
    cache_dir = OUT / "annotate_cache" / src.stem

    results = {}
    for spec in a.annotators:
        name, res = annotate(df, id_col, text_col, spec, standards, a.workers, cache_dir)
        results[name] = res
        print(f"{spec}: gán xong {sum(r['done'] for r in res)}/{len(res)} dòng")

    lab = df.copy()
    names = list(results)
    for k, name in enumerate(names, 1):
        lab[f"AI{k}_{name}_is_env"] = [r["is_env"] for r in results[name]]
        lab[f"AI{k}_{name}_primary"] = [r["primary"] for r in results[name]]
        lab[f"AI{k}_{name}_labels"] = ["; ".join(r["labels"]) for r in results[name]]

    majority, agree, review, union_desc, evidence = [], [], [], [], []
    for i in range(len(lab)):
        votes = [results[n][i] for n in names if results[n][i]["done"]]
        need = max(1, len(votes) // 2 + 1)
        cnt = Counter(l for v in votes for l in v["labels"])
        maj = [l for l, c in cnt.items() if c >= need]
        env_votes = {v["is_env"] for v in votes}
        label_sets = {frozenset(v["labels"]) for v in votes}
        same = len(votes) == len(names) and len(env_votes) == 1 and len(label_sets) == 1
        majority.append("; ".join(maj))
        agree.append("đồng ý" if same else ("thiếu kết quả AI" if len(votes) < len(names) else "lệch"))
        review.append(not same)
        union_desc.append(gri_description(sorted(cnt), by_code))
        evidence.append(next((v["evidence"] for v in votes if v["evidence"]), ""))
    lab["ai_majority_labels"] = majority
    lab["ai_agreement"] = agree
    lab["gri_description"] = union_desc          # cột mô tả GRI để người đối chiếu
    lab["ai_evidence"] = evidence

    has_human = all(c in lab for c in HUMAN_COLS[:2])
    if has_human:
        human = [set(parse_disclosures(x)) for x in lab["labels (A00)"]]
        lab["ai_vs_A00"] = ["khớp" if set(parse_disclosures(m)) == h else "khác" for m, h in zip(majority, human)]
        review = [r or v == "khác" for r, v in zip(review, lab["ai_vs_A00"])]
    else:  # chưa có người gán: điền sẵn nhãn đa số để người sửa
        lab["is_environmental (A00)"] = [any(results[n][i]["is_env"] for n in names) for i in range(len(lab))]
        lab["labels (A00)"] = majority
        lab["evidence (A00)"] = [f"{m.split(';')[0]}: «{e}»" if m and e else "" for m, e in zip(majority, evidence)]
        lab["note (A00)"] = ""
        lab["annotation_status"] = "ai_prefilled"
    lab["needs_human_review"] = review

    out = Path(a.out) if a.out else src.with_name(src.stem + "_label.xlsx")
    if out.resolve() != src.resolve():
        shutil.copy(src, out)
    new_sheet = f"{sheet}_label"
    with pd.ExcelWriter(out, engine="openpyxl", mode="a", if_sheet_exists="replace") as w:
        lab.to_excel(w, sheet_name=new_sheet, index=False)

    wb = load_workbook(out)
    ws = wb[new_sheet]
    yellow = PatternFill("solid", fgColor="FFF2CC")
    col_review = list(lab.columns).index("needs_human_review") + 1
    for row in ws.iter_rows(min_row=2):
        if row[col_review - 1].value:
            for c in row:
                c.fill = yellow
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    wb.save(out)

    stats = {
        "file": str(out), "sheet": new_sheet, "n_rows": len(lab), "annotators": a.annotators,
        "agreement": Counter(agree),
        "needs_human_review": int(sum(review)),
        "ai_env_rate": {n: round(sum(bool(r["is_env"]) for r in results[n]) / len(lab), 3) for n in names},
    }
    if has_human:
        stats["ai_majority_vs_A00"] = Counter(lab["ai_vs_A00"])
        human_env = lab["is_environmental (A00)"].astype(bool).tolist()
        maj_env = [any(results[n][i]["is_env"] for n in names) for i in range(len(lab))]
        stats["env_agreement_with_A00"] = round(sum(a_ == b for a_, b in zip(maj_env, human_env)) / len(lab), 3)
    (OUT / f"annotate_report_{src.stem}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

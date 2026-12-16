"""Diagnostic experiment: split structured OCR tables into header-linked rows.

This does not alter training, holdout, or production outputs. The three files in
test_file are smoke diagnostics and overlap companies represented in training.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "test_file"
OUTPUT_ROOT = ROOT / "outputs" / "experiments" / "table_row_split_2026-12-16"
REPORT_JSON = ROOT / "reports" / "table_row_split_experiment_2026-12-16.json"
REPORT_MD = ROOT / "reports" / "table_row_split_experiment_2026-12-16.md"
STEMS = ["DPM_2024_BCTN", "TLG_2021_BCTN", "VGT_2023_BCTN"]
CODE_RE = re.compile(r"GRI\s*(\d{3})\s*-\s*(\d+)", re.I)
ROW_ID_RE = re.compile(r"^(.*)__ROW_(\d{4})$")


def clean(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def parse_codes(value):
    return {f"GRI {m.group(1)}-{m.group(2)}" for m in CODE_RE.finditer(clean(value))}


def table_rows(value):
    try:
        payload = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    columns, rows = payload.get("columns"), payload.get("rows")
    if not isinstance(columns, list) or not isinstance(rows, list):
        return []
    parsed = []
    for row in rows:
        if not isinstance(row, list) or not any(clean(cell) for cell in row):
            continue
        cells = [f"{clean(columns[i])}: {clean(cell)}" if i < len(columns) and clean(columns[i])
                 else clean(cell) for i, cell in enumerate(row) if clean(cell)]
        if cells:
            parsed.append(" | ".join(cells))
    return parsed


def make_row_split_workbook(source: Path, destination: Path):
    blocks = pd.read_excel(source, sheet_name="Blocks")
    output_rows, mapping = [], {}
    structured_tables = expanded_rows = 0
    for _, series in blocks.iterrows():
        original = series.to_dict()
        original_id = clean(original.get("block_id"))
        order_value = pd.to_numeric(original.get("reading_order"), errors="coerce")
        base_order = int(order_value) if pd.notna(order_value) else 0
        rows = table_rows(original.get("table_json")) if clean(original.get("content_type")).startswith("table") else []
        if not rows:
            original["reading_order"] = base_order * 100 + 50
            output_rows.append(original)
            mapping[original_id] = [original_id]
            continue
        structured_tables += 1
        child_ids = []
        base_order *= 100
        for index, row_text in enumerate(rows, 1):
            child = dict(original)
            child_id = f"{original_id}__ROW_{index:04d}"
            child["block_id"] = child_id
            child["reading_order"] = base_order + index
            child["text"] = row_text
            child["table_json"] = None
            child_ids.append(child_id)
            output_rows.append(child)
            expanded_rows += 1
        mapping[original_id] = child_ids
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_excel(destination, sheet_name="Blocks", index=False)
    return mapping, {"structured_tables": structured_tables, "expanded_rows": expanded_rows,
                     "input_blocks": len(blocks), "experiment_blocks": len(output_rows)}


def read_detail_predictions(path: Path):
    frame = pd.read_excel(path, sheet_name="Labels")
    results = {}
    for row in frame.to_dict("records"):
        block_id = clean(row.get("block_id"))
        matched = ROW_ID_RE.match(block_id)
        original_id = matched.group(1) if matched else block_id
        results.setdefault(original_id, {"codes": set(), "pending": set(), "candidates": set(), "env": False})
        dest = results[original_id]
        dest["codes"].update(parse_codes(row.get("gri_codes")))
        dest["pending"].update(parse_codes(row.get("review_codes")))
        dest["candidates"].update(parse_codes(row.get("candidates")))
        dest["env"] = dest["env"] or bool(row.get("is_environmental"))
    return results


def read_gold(path: Path):
    frame = pd.read_excel(path, sheet_name="Blocks")
    result = {}
    for row in frame.to_dict("records"):
        env = row.get("is_environmental")
        if pd.isna(env):
            env = None
        elif isinstance(env, str):
            env = env.strip().casefold() in {"true", "1", "yes", "y", "đúng"}
        else:
            env = bool(env)
        result[clean(row.get("block_id"))] = {"env": env, "codes": parse_codes(row.get("gri_disclosure"))}
    return result


def score(predictions, gold):
    eval_ids = [block_id for block_id, row in gold.items() if row["env"] is not None]
    tp = fp = fn = proposal_tp = proposal_fp = proposal_fn = exact = disclosure_blocks = 0
    candidate_hits = candidate_support = 0
    for block_id in eval_ids:
        truth = gold[block_id]["codes"]
        pred = predictions.get(block_id, {"codes": set(), "pending": set(), "candidates": set()})
        guess = pred["codes"]
        tp += len(truth & guess); fp += len(guess - truth); fn += len(truth - guess)
        proposed = guess | pred["pending"]
        proposal_tp += len(truth & proposed); proposal_fp += len(proposed - truth)
        proposal_fn += len(truth - proposed)
        if truth:
            disclosure_blocks += 1
            exact += truth == guess
            candidate_hits += len(truth & pred["candidates"])
            candidate_support += len(truth)

    def prf(a, b, c):
        precision = a / (a + b) if a + b else 0.0
        recall = a / (a + c) if a + c else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"precision": precision, "recall": recall, "f1": f1,
                "tp": a, "fp": b, "fn": c}

    return {
        "disclosure_final": prf(tp, fp, fn),
        "proposals_including_pending": prf(proposal_tp, proposal_fp, proposal_fn),
        "exact_match_blocks": exact, "disclosure_blocks": disclosure_blocks,
        "candidate_hits": candidate_hits, "candidate_support": candidate_support,
        "candidate_recall": candidate_hits / candidate_support if candidate_support else None,
        "evaluated_labeled_blocks": len(eval_ids),
    }


def aggregate_metrics(per_document):
    sums = Counter()
    exact = blocks = candidate_hits = candidate_support = eval_rows = 0
    for item in per_document.values():
        m = item["metrics"]
        for group in ("disclosure_final", "proposals_including_pending"):
            for key in ("tp", "fp", "fn"):
                sums[f"{group}.{key}"] += m[group][key]
        exact += m["exact_match_blocks"]; blocks += m["disclosure_blocks"]
        candidate_hits += m["candidate_hits"]; candidate_support += m["candidate_support"]
        eval_rows += m["evaluated_labeled_blocks"]

    def build(group):
        a, b, c = (sums[f"{group}.{k}"] for k in ("tp", "fp", "fn"))
        p = a / (a + b) if a + b else 0.0
        r = a / (a + c) if a + c else 0.0
        return {"tp": a, "fp": b, "fn": c, "precision": p, "recall": r,
                "f1": 2 * p * r / (p + r) if p + r else 0.0}

    return {"disclosure_final": build("disclosure_final"),
            "proposals_including_pending": build("proposals_including_pending"),
            "exact_match_blocks": exact, "disclosure_blocks": blocks,
            "exact_match_rate": exact / blocks if blocks else None,
            "candidate_hits": candidate_hits, "candidate_support": candidate_support,
            "candidate_recall": candidate_hits / candidate_support if candidate_support else None,
            "evaluated_labeled_blocks": eval_rows}


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    detail = {"scope": "diagnostic_only_three_ocr_files_company_overlap_with_train",
              "training_or_holdout_modified": False, "documents": {}}
    baseline_docs, split_docs = {}, {}
    for stem in STEMS:
        source = TEST_DIR / f"{stem}.output.xlsx"
        gold_path = TEST_DIR / f"{stem}_gan_nhan_GRI.xlsx"
        baseline_path = ROOT / "outputs" / "labeled" / f"{stem}.gri_details.xlsx"
        transformed = OUTPUT_ROOT / "input" / f"{stem}.output.xlsx"
        mapping, coverage = make_row_split_workbook(source, transformed)
        prediction_dir = OUTPUT_ROOT / "predictions" / stem
        command = [sys.executable, "-m", "vigri.label_excel", str(transformed), "--no-llm",
                   "--out-dir", str(prediction_dir)]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode:
            raise RuntimeError(f"row-split run failed for {stem}: {run.stderr[-3000:]}")
        gold = read_gold(gold_path)
        split_prediction = read_detail_predictions(prediction_dir / f"{stem}.gri_details.xlsx")
        baseline_prediction = read_detail_predictions(baseline_path)
        # Collapse child predictions to the original table block identity by set union.
        collapsed = {}
        for original_id, child_ids in mapping.items():
            aggregate = {"codes": set(), "pending": set(), "candidates": set(), "env": False}
            for child_id in child_ids:
                row = split_prediction.get(child_id, {})
                for field in ("codes", "pending", "candidates"):
                    aggregate[field].update(row.get(field, set()))
                aggregate["env"] = aggregate["env"] or row.get("env", False)
            collapsed[original_id] = aggregate
        detail["documents"][stem] = {
            "coverage": coverage,
            "baseline": score(baseline_prediction, gold),
            "row_split": score(collapsed, gold),
        }
        baseline_docs[stem] = {"metrics": detail["documents"][stem]["baseline"]}
        split_docs[stem] = {"metrics": detail["documents"][stem]["row_split"]}
    detail["aggregate"] = {"baseline": aggregate_metrics(baseline_docs),
                            "row_split": aggregate_metrics(split_docs)}
    detail["interpretation"] = (
        "Predictions from table rows were unioned back to the source block before scoring. "
        "This is a smoke-test diagnostic, not an independent benchmark; do not tune or claim "
        "generalization from these three reports."
    )
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    base, split = detail["aggregate"]["baseline"], detail["aggregate"]["row_split"]
    lines = [
        "# Thử nghiệm tách bảng OCR theo hàng",
        "",
        "Phạm vi: ba workbook trong `test_file`; đây là smoke-test, công ty có báo cáo khác trong train. Không sửa train/holdout hay nhãn gốc. Mỗi hàng giữ cặp header–giá trị, chạy baseline-only, rồi hợp nhất mã về block ban đầu để chấm cùng nhãn tham chiếu.",
        "",
        "| Cách chạy | P | R | F1 | Exact match | Candidate recall |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Baseline block hiện tại | {base['disclosure_final']['precision']:.1%} | {base['disclosure_final']['recall']:.1%} | {base['disclosure_final']['f1']:.1%} | {base['exact_match_blocks']}/{base['disclosure_blocks']} ({base['exact_match_rate']:.1%}) | {base['candidate_recall']:.1%} |",
        f"| Tách hàng rồi hợp nhất mã | {split['disclosure_final']['precision']:.1%} | {split['disclosure_final']['recall']:.1%} | {split['disclosure_final']['f1']:.1%} | {split['exact_match_blocks']}/{split['disclosure_blocks']} ({split['exact_match_rate']:.1%}) | {split['candidate_recall']:.1%} |",
        "",
        "Không dùng kết quả này để chọn ngưỡng hay tuyên bố chất lượng tổng quát. Xem JSON đi kèm để biết coverage mỗi tài liệu và số hàng được tách.",
        "",
        f"Artifacts thử nghiệm (ignored output): `{OUTPUT_ROOT.relative_to(ROOT).as_posix()}`.",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_MD)
    print(REPORT_JSON)
    print(json.dumps(detail["aggregate"], ensure_ascii=False))


if __name__ == "__main__":
    main()

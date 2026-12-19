"""Evaluate parent-table retrieval plus row-local decision (baseline proxy only).

This is an offline smoke-test experiment. It does not modify production code,
training data, or held-out splits. LLM row decisions are intentionally not
claimed: the local Ollama API must be available before that stage can run.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from evaluate_table_row_split import (
    OUTPUT_ROOT as ROW_OUTPUT_ROOT,
    REPORT_JSON as ROW_REPORT_JSON,
    ROOT,
    STEMS,
    TEST_DIR,
    aggregate_metrics,
    make_row_split_workbook,
    read_gold,
    score,
)

HYBRID_JSON = ROOT / "reports" / "table_hybrid_experiment_2026-12-16.json"
HYBRID_MD = ROOT / "reports" / "table_hybrid_experiment_2026-12-16.md"
CODE_RE = re.compile(r"GRI\s*\d{3}\s*-\s*\d+", re.I)
ROW_ID_RE = re.compile(r"^(.*)__ROW_(\d{4})$")
MAX_ROW_ADDITIONS = 3


def ordered_codes(value):
    result = []
    for match in CODE_RE.finditer(str(value or "")):
        code = re.sub(r"\s+", " ", match.group(0)).upper().replace("GRI ", "GRI ")
        code = re.sub(r"\s*-\s*", "-", code)
        if code not in result:
            result.append(code)
    return result


def read_predictions(path: Path):
    frame = pd.read_excel(path, sheet_name="Labels")
    result = {}
    for row in frame.to_dict("records"):
        block_id = str(row.get("block_id") or "").strip()
        match = ROW_ID_RE.match(block_id)
        parent_id = match.group(1) if match else block_id
        result[block_id] = {
            "parent_id": parent_id,
            "codes": set(ordered_codes(row.get("gri_codes"))),
            "pending": set(ordered_codes(row.get("review_codes"))),
            "candidates": set(ordered_codes(row.get("candidates"))),
            "candidate_order": ordered_codes(row.get("candidates")),
            "env": bool(row.get("is_environmental")),
            "evidence": row.get("evidence") or "",
        }
    return result


def hybrid_candidate_order(parent_candidates, row_predictions, child_ids):
    """Preserve all parent candidates, then append up to three row-consensus candidates."""
    selected = list(parent_candidates)
    row_votes = Counter()
    row_rank_score = Counter()
    for child_id in child_ids:
        row = row_predictions.get(child_id, {})
        for rank, code in enumerate(row.get("candidate_order", []), 1):
            row_votes[code] += 1
            row_rank_score[code] += 1.0 / rank
    row_ranked = sorted(row_votes, key=lambda code: (-row_votes[code], -row_rank_score[code], code))
    additions = 0
    for code in row_ranked:
        if code not in selected:
            selected.append(code)
            additions += 1
        if additions >= MAX_ROW_ADDITIONS:
            break
    return selected


def main():
    row_report = json.loads(ROW_REPORT_JSON.read_text(encoding="utf-8"))
    result = {
        "scope": "diagnostic_only_three_ocr_files_company_overlap_with_train",
        "training_or_holdout_modified": False,
        "llm_row_decision_executed": False,
        "llm_limitation": "Ollama API at localhost:11434 was unavailable during the run; row decisions below use the existing baseline-only classifier.",
        "candidate_policy": {"parent_table_candidates": "preserve all ranked parent candidates",
                             "row_candidate_additions": MAX_ROW_ADDITIONS,
                             "aggregation": "parent candidates first, append up to three row-consensus codes"},
        "documents": {},
    }
    baseline_docs, row_docs, hybrid_docs = {}, {}, {}

    for stem in STEMS:
        source = TEST_DIR / f"{stem}.output.xlsx"
        gold = read_gold(TEST_DIR / f"{stem}_gan_nhan_GRI.xlsx")
        transformed = ROW_OUTPUT_ROOT / "input" / f"{stem}.output.xlsx"
        mapping, coverage = make_row_split_workbook(source, transformed)
        base_path = ROOT / "outputs" / "labeled" / f"{stem}.gri_details.xlsx"
        row_path = ROW_OUTPUT_ROOT / "predictions" / stem / f"{stem}.gri_details.xlsx"
        baseline = read_predictions(base_path)
        row_predictions = read_predictions(row_path)

        row_collapsed, hybrid = {}, {}
        for parent_id, child_ids in mapping.items():
            row_agg = {"codes": set(), "pending": set(), "candidates": set(), "env": False}
            for child_id in child_ids:
                pred = row_predictions.get(child_id, {})
                row_agg["codes"].update(pred.get("codes", set()))
                row_agg["pending"].update(pred.get("pending", set()))
                row_agg["candidates"].update(pred.get("candidates", set()))
                row_agg["env"] = row_agg["env"] or pred.get("env", False)
            row_collapsed[parent_id] = row_agg

            parent_prediction = baseline.get(parent_id, {})
            chosen_candidates = hybrid_candidate_order(
                parent_prediction.get("candidate_order", []), row_predictions, child_ids)
            hybrid[parent_id] = {**row_agg, "candidates": set(chosen_candidates)}

        metrics = {
            "coverage": coverage,
            "baseline_parent": score(baseline, gold),
            "row_local_decision": score(row_collapsed, gold),
            "hybrid_parent_retrieval_row_decision": score(hybrid, gold),
        }
        result["documents"][stem] = metrics
        baseline_docs[stem] = {"metrics": metrics["baseline_parent"]}
        row_docs[stem] = {"metrics": metrics["row_local_decision"]}
        hybrid_docs[stem] = {"metrics": metrics["hybrid_parent_retrieval_row_decision"]}

    result["aggregate"] = {
        "baseline_parent": aggregate_metrics(baseline_docs),
        "row_local_decision": aggregate_metrics(row_docs),
        "hybrid_parent_retrieval_row_decision": aggregate_metrics(hybrid_docs),
    }
    result["interpretation"] = (
        "The hybrid candidate list combines parent-level candidates with row candidate consensus. "
        "Final code decisions and evidence are still produced by the baseline-only row runs, not an LLM. "
        "This tests candidate coverage and a baseline proxy, not the proposed full LLM architecture."
    )
    HYBRID_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    b = result["aggregate"]["baseline_parent"]
    r = result["aggregate"]["row_local_decision"]
    h = result["aggregate"]["hybrid_parent_retrieval_row_decision"]
    lines = [
        "# Th? nghi?m hybrid: retrieve theo b?ng, quy?t ??nh theo h?ng",
        "",
        "Candidate hybrid gi? t?t c? ?ng vi?n b?ng cha theo th? h?ng, r?i b? sung t?i ?a 3 m? c? ??ng thu?n t? c?c h?ng. Quy?t ??nh nh?n/evidence v?n d?ng baseline tr?n t?ng h?ng v? h?p nh?t v? block g?c; ch?a ch?y LLM.",
        "",
        "| Ph??ng ?n | Final F1 | Exact match | Candidate recall |",
        "|---|---:|---:|---:|",
        f"| Baseline block cha | {b['disclosure_final']['f1']:.1%} | {b['exact_match_blocks']}/{b['disclosure_blocks']} ({b['exact_match_rate']:.1%}) | {b['candidate_recall']:.1%} |",
        f"| Ch? t?ch h?ng | {r['disclosure_final']['f1']:.1%} | {r['exact_match_blocks']}/{r['disclosure_blocks']} ({r['exact_match_rate']:.1%}) | {r['candidate_recall']:.1%} |",
        f"| Hybrid candidates + quy?t ??nh baseline theo h?ng | {h['disclosure_final']['f1']:.1%} | {h['exact_match_blocks']}/{h['disclosure_blocks']} ({h['exact_match_rate']:.1%}) | {h['candidate_recall']:.1%} |",
        "",
        "**Gi?i h?n:** ??y l? smoke-test tr?n ba workbook; c?c c?ng ty c? b?o c?o trong train. Ollama API kh?ng kh? d?ng n?n ch?a ??nh gi? LLM ch?n m?/evidence theo h?ng. Kh?ng d?ng k?t qu? n?y ?? ch?n ng??ng hay tuy?n b? ch?t l??ng t?ng qu?t.",
        "",
        "JSON chi ti?t: `table_hybrid_experiment_2026-12-16.json`.",
    ]
    HYBRID_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(HYBRID_MD)
    print(HYBRID_JSON)
    print(json.dumps(result["aggregate"], ensure_ascii=False))


if __name__ == "__main__":
    main()

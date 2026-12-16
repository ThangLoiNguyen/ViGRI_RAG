"""Audit OCR workbooks against their annotated twins and latest baseline-only runs.

The three files in test_file are document-level UI diagnostics, not a company-held-out
benchmark. This script does not tune thresholds, prompts, or the taxonomy.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import openpyxl
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "test_file"
PRED_DIR = ROOT / "outputs" / "labeled"
REPORTS = ROOT / "reports"
STEMS = ["DPM_2024_BCTN", "TLG_2021_BCTN", "VGT_2023_BCTN"]
CODE_RE = re.compile(r"GRI\s*(\d{3})\s*-\s*(\d+)", re.I)
QUOTE_RE = re.compile(r"«([^»]+)»")
BASE_FIELDS = ["document_id", "block_id", "reading_order", "page", "content_type", "chapter", "section",
               "subsection", "heading", "bbox_left", "bbox_top", "bbox_right", "bbox_bottom", "text",
               "context_text", "table_json"]


def clean(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def codes(value):
    return {f"GRI {m.group(1)}-{m.group(2)}" for m in CODE_RE.finditer(str(value or ""))}


def boolean(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "đúng"}:
        return True
    if text in {"false", "0", "no", "n", "sai"}:
        return False
    return None


def normalized(text):
    return unicodedata.normalize("NFD", str(text or "")).casefold()


def read_sheet(path, sheet):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    iterator = ws.iter_rows(values_only=True)
    headers = [str(x) if x is not None else "" for x in next(iterator)]
    result = []
    for row in iterator:
        item = {h: row[i] if i < len(row) else None for i, h in enumerate(headers) if h}
        result.append(item)
    wb.close()
    return result


def compare_non_block_sheets(raw_path, gold_path):
    raw_wb = openpyxl.load_workbook(raw_path, read_only=True, data_only=True)
    gold_wb = openpyxl.load_workbook(gold_path, read_only=True, data_only=True)
    raw_names, gold_names = set(raw_wb.sheetnames), set(gold_wb.sheetnames)
    shared = sorted((raw_names & gold_names) - {"Blocks"})
    equal = {}
    for name in shared:
        equal[name] = list(raw_wb[name].values) == list(gold_wb[name].values)
    added = sorted(gold_names - raw_names)
    raw_wb.close()
    gold_wb.close()
    return {"shared_non_block_sheets": shared, "shared_non_block_sheets_exact": equal,
            "annotated_only_sheets": added}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p is not None and r is not None and p + r else 0.0 if p is not None and r is not None else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def audit_one(stem):
    raw_path = TEST_DIR / f"{stem}.output.xlsx"
    gold_path = TEST_DIR / f"{stem}_gan_nhan_GRI.xlsx"
    pred_path = PRED_DIR / f"{stem}.gri_details.xlsx"
    raw, gold = read_sheet(raw_path, "Blocks"), read_sheet(gold_path, "Blocks")
    pred = read_sheet(pred_path, "Labels") if pred_path.exists() else []
    sheet_audit = compare_non_block_sheets(raw_path, gold_path)

    raw_by_id = {str(r.get("block_id")): r for r in raw}
    gold_by_id = {str(r.get("block_id")): r for r in gold}
    pred_by_id = {str(r.get("block_id")): r for r in pred}
    raw_ids, gold_ids = list(raw_by_id), list(gold_by_id)
    common_ids = set(raw_by_id) & set(gold_by_id)
    exact_text = sum(clean(raw_by_id[k].get("text")) == clean(gold_by_id[k].get("text")) for k in common_ids)
    exact_base_rows = sum(all(clean(raw_by_id[k].get(field)) == clean(gold_by_id[k].get(field))
                              for field in BASE_FIELDS if field in raw_by_id[k] and field in gold_by_id[k])
                          for k in common_ids)
    field_diffs = Counter()
    for block_id in common_ids:
        for field in BASE_FIELDS:
            if field in raw_by_id[block_id] and field in gold_by_id[block_id] and \
                    clean(raw_by_id[block_id].get(field)) != clean(gold_by_id[block_id].get(field)):
                field_diffs[field] += 1

    gold_rows = {}
    gold_labelled, gold_env_count, gold_codes_by_block = 0, 0, {}
    code_support = Counter()
    evidence_quotes = evidence_valid = 0
    evidence_bad_ids = []
    false_env_with_code = []
    for block_id, row in gold_by_id.items():
        env = boolean(row.get("is_environmental"))
        label_codes = codes(row.get("gri_disclosure"))
        if env is not None:
            gold_labelled += 1
        if env is True:
            gold_env_count += 1
        if label_codes:
            for code in label_codes:
                code_support[code] += 1
            if env is False:
                false_env_with_code.append(block_id)
        gold_rows[block_id] = {"env": env, "codes": label_codes}
        gold_codes_by_block[block_id] = label_codes
        evidence = str(row.get("evidence") or "")
        target_norm = normalized(row.get("text"))
        quotes = QUOTE_RE.findall(evidence)
        for quote in quotes:
            evidence_quotes += 1
            if normalized(quote).strip(" .…") in target_norm:
                evidence_valid += 1
            else:
                evidence_bad_ids.append(block_id)

    # Current baseline-only run; an omitted block means the environment filter did not pass it.
    env_pred, pred_codes, pending_codes = {}, {}, {}
    review_count = recommended_count = 0
    review_tiers = Counter()
    level_counts = Counter()
    pred_candidates = {}
    pred_evidence_quotes = pred_evidence_valid = 0
    pred_evidence_bad_ids = []
    for block_id, row in pred_by_id.items():
        env_pred[block_id] = boolean(row.get("is_environmental")) is True
        pred_codes[block_id] = codes(row.get("gri_disclosure"))
        pending_codes[block_id] = codes(row.get("review_codes"))
        level_counts[str(row.get("label_level") or "(blank)")] += 1
        tier = str(row.get("review_tier") or ("REQUIRED" if boolean(row.get("needs_review")) is True
                                                else "RECOMMENDED" if boolean(row.get("review_recommended")) is True
                                                else "NOT_FLAGGED")).upper()
        review_tiers[tier] += 1
        review_count += tier == "REQUIRED"
        recommended_count += tier == "RECOMMENDED"
        pred_candidates[block_id] = codes(row.get("candidates"))
        target_norm = normalized(row.get("text"))
        for quote in QUOTE_RE.findall(str(row.get("evidence") or "")):
            pred_evidence_quotes += 1
            if normalized(quote).strip(" .…") in target_norm:
                pred_evidence_valid += 1
            else:
                pred_evidence_bad_ids.append(block_id)

    eval_ids = [k for k, row in gold_rows.items() if row["env"] is not None]
    env_tp = sum(gold_rows[k]["env"] is True and env_pred.get(k, False) for k in eval_ids)
    env_fp = sum(gold_rows[k]["env"] is False and env_pred.get(k, False) for k in eval_ids)
    env_fn = sum(gold_rows[k]["env"] is True and not env_pred.get(k, False) for k in eval_ids)
    label_tp = label_fp = label_fn = exact = disclosure_n = 0
    proposal_tp = proposal_fp = proposal_fn = 0
    per_code = {}
    for k in eval_ids:
        truth, guess = gold_rows[k]["codes"], pred_codes.get(k, set())
        label_tp += len(truth & guess)
        label_fp += len(guess - truth)
        label_fn += len(truth - guess)
        proposed = guess | pending_codes.get(k, set())
        proposal_tp += len(truth & proposed)
        proposal_fp += len(proposed - truth)
        proposal_fn += len(truth - proposed)
        if truth:
            disclosure_n += 1
            exact += truth == guess
    for code in sorted(set(code_support) | {c for s in pred_codes.values() for c in s}):
        tp = sum(code in gold_rows[k]["codes"] and code in pred_codes.get(k, set()) for k in eval_ids)
        fp = sum(code not in gold_rows[k]["codes"] and code in pred_codes.get(k, set()) for k in eval_ids)
        fn = sum(code in gold_rows[k]["codes"] and code not in pred_codes.get(k, set()) for k in eval_ids)
        per_code[code] = prf(tp, fp, fn)

    tier_quality = Counter()
    for block_id in eval_ids:
        row = pred_by_id.get(block_id)
        if not row:
            continue
        tier = str(row.get("review_tier") or ("REQUIRED" if boolean(row.get("needs_review")) is True
                                                else "RECOMMENDED" if boolean(row.get("review_recommended")) is True
                                                else "NOT_FLAGGED")).upper()
        is_exact = (gold_rows[block_id]["env"] == env_pred.get(block_id, False)
                    and gold_rows[block_id]["codes"] == pred_codes.get(block_id, set()))
        tier_quality[(tier, "rows")] += 1
        tier_quality[(tier, "exact")] += int(is_exact)

    candidate_total = candidate_hits = 0
    for k in eval_ids:
        truth = gold_rows[k]["codes"]
        if truth:
            candidate_total += len(truth)
            candidate_hits += len(truth & pred_candidates.get(k, set()))

    discrepancies = []
    for block_id in eval_ids:
        truth = gold_rows[block_id]["codes"]
        guess = pred_codes.get(block_id, set())
        if truth != guess or gold_rows[block_id]["env"] != env_pred.get(block_id, False):
            source = gold_by_id[block_id]
            result = pred_by_id.get(block_id, {})
            discrepancies.append({
                "block_id": block_id, "page": source.get("page"),
                "gold_environmental": gold_rows[block_id]["env"],
                "pred_environmental": env_pred.get(block_id, False),
                "gold_codes": "; ".join(sorted(truth)), "predicted_codes": "; ".join(sorted(guess)),
                "pending_review_codes": "; ".join(sorted(pending_codes.get(block_id, set()))),
                "proposed_codes_including_review": "; ".join(sorted(guess | pending_codes.get(block_id, set()))),
                "false_negative_codes": "; ".join(sorted(truth - guess)),
                "false_positive_codes": "; ".join(sorted(guess - truth)),
                "candidate_recall_hit": bool(truth & pred_candidates.get(block_id, set())) if truth else None,
                "needs_review": boolean(result.get("needs_review")),
                "review_tier": result.get("review_tier"),
                "review_recommended": boolean(result.get("review_recommended")),
                "review_reason": result.get("review_reason"), "evidence": result.get("evidence"),
                "text": source.get("text"),
            })

    return {
        "files": {"ocr": raw_path.name, "annotated": gold_path.name, "latest_baseline_details": pred_path.name},
        "workbook_sheets": sheet_audit,
        "ocr_pair": {
            "ocr_blocks": len(raw), "annotated_blocks": len(gold), "unique_ocr_block_ids": len(raw_by_id),
            "unique_annotated_block_ids": len(gold_by_id), "matching_block_ids": len(common_ids),
            "only_in_ocr": len(set(raw_ids) - set(gold_ids)), "only_in_annotated": len(set(gold_ids) - set(raw_ids)),
            "same_block_order": raw_ids == gold_ids,
            "exact_same_text_blocks": exact_text, "text_identity_rate": exact_text / len(common_ids) if common_ids else None,
            "exact_same_base_field_blocks": exact_base_rows, "base_field_differences": dict(field_diffs),
        },
        "annotated_reference": {
            "blocks_with_environment_label": gold_labelled, "environment_true": gold_env_count,
            "environment_false": sum(v["env"] is False for v in gold_rows.values()),
            "environment_blank": sum(v["env"] is None for v in gold_rows.values()),
            "disclosure_blocks": sum(bool(v["codes"]) for v in gold_rows.values()),
            "disclosure_code_occurrences": sum(code_support.values()), "per_code_support": dict(sorted(code_support.items())),
            "evidence_quotes": evidence_quotes, "evidence_quotes_contained_in_target": evidence_valid,
            "evidence_quote_target_rate": evidence_valid / evidence_quotes if evidence_quotes else None,
            "evidence_mismatch_blocks": len(set(evidence_bad_ids)), "evidence_mismatch_block_ids": sorted(set(evidence_bad_ids)),
            "false_environment_rows_with_disclosure": false_env_with_code,
        },
        "current_baseline_diagnostic": {
            "prediction_rows_after_environment_filter": len(pred), "predicted_environment_true": sum(env_pred.values()),
            "label_level_counts": dict(level_counts), "review_tier_counts": dict(review_tiers),
            "needs_review_rows": review_count, "review_required_rows": review_count,
            "review_rate": review_count / len(pred) if pred else None,
            "review_recommended_rows": recommended_count,
            "review_recommended_rate": recommended_count / len(pred) if pred else None,
            "any_human_attention_rows": review_count + recommended_count,
            "any_human_attention_rate": (review_count + recommended_count) / len(pred) if pred else None,
            "label_exact_match_by_review_tier": {
                tier: {"rows": counts["rows"], "exact_matches": counts["exact"],
                       "exact_match_rate": counts["exact"] / counts["rows"] if counts["rows"] else None}
                for tier in ("REQUIRED", "RECOMMENDED", "NOT_FLAGGED")
                if (counts := {key: tier_quality[(tier, key)] for key in ("rows", "exact")})["rows"]
            },
            "environment_filter_on_labeled_blocks": prf(env_tp, env_fp, env_fn),
            "disclosure_micro_all_labeled_blocks": prf(label_tp, label_fp, label_fn),
            "disclosure_proposal_micro_including_review": prf(proposal_tp, proposal_fp, proposal_fn),
            "disclosure_exact_match_blocks": exact, "disclosure_blocks": disclosure_n,
            "disclosure_exact_match_rate": exact / disclosure_n if disclosure_n else None,
            "fused_candidate_label_recall": candidate_hits / candidate_total if candidate_total else None,
            "candidate_label_hits": candidate_hits, "candidate_label_support": candidate_total,
            "predicted_evidence_quotes": pred_evidence_quotes,
            "predicted_evidence_quotes_contained_in_target": pred_evidence_valid,
            "predicted_evidence_quote_target_rate": pred_evidence_valid / pred_evidence_quotes if pred_evidence_quotes else None,
            "predicted_evidence_mismatch_block_ids": sorted(set(pred_evidence_bad_ids)),
            "per_code": per_code,
        },
        "discrepancies": discrepancies,
    }


def main():
    results = [audit_one(stem) for stem in STEMS]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "three OCR UI smoke-test documents; descriptive comparison only, not company-held-out benchmark",
        "baseline_mode": "current code, --no-llm, no threshold/prompt tuning on these documents",
        "documents": results,
    }
    json_path = REPORTS / "test_file_audit_2026-12-16.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = [row for doc in results for row in doc["discrepancies"]]
    xlsx_path = REPORTS / "test_file_comparison_2026-12-16.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame([{
            "document": doc["files"]["ocr"], **doc["ocr_pair"],
            "gold_labelled_blocks": doc["annotated_reference"]["blocks_with_environment_label"],
            "gold_environment_true": doc["annotated_reference"]["environment_true"],
            "gold_disclosure_blocks": doc["annotated_reference"]["disclosure_blocks"],
            "baseline_prediction_rows": doc["current_baseline_diagnostic"]["prediction_rows_after_environment_filter"],
            "baseline_env_precision": doc["current_baseline_diagnostic"]["environment_filter_on_labeled_blocks"]["precision"],
            "baseline_env_recall": doc["current_baseline_diagnostic"]["environment_filter_on_labeled_blocks"]["recall"],
            "baseline_env_f1": doc["current_baseline_diagnostic"]["environment_filter_on_labeled_blocks"]["f1"],
            "baseline_disclosure_micro_precision": doc["current_baseline_diagnostic"]["disclosure_micro_all_labeled_blocks"]["precision"],
            "baseline_disclosure_micro_recall": doc["current_baseline_diagnostic"]["disclosure_micro_all_labeled_blocks"]["recall"],
            "baseline_disclosure_micro_f1": doc["current_baseline_diagnostic"]["disclosure_micro_all_labeled_blocks"]["f1"],
            "baseline_disclosure_exact_match": doc["current_baseline_diagnostic"]["disclosure_exact_match_rate"],
            "baseline_candidate_recall": doc["current_baseline_diagnostic"]["fused_candidate_label_recall"],
            "baseline_review_rate": doc["current_baseline_diagnostic"]["review_rate"],
            "baseline_review_required": doc["current_baseline_diagnostic"]["review_required_rows"],
            "baseline_review_recommended": doc["current_baseline_diagnostic"]["review_recommended_rows"],
            "baseline_review_recommended_rate": doc["current_baseline_diagnostic"]["review_recommended_rate"],
        } for doc in results]).to_excel(writer, sheet_name="Overview", index=False)
        pd.DataFrame(rows).to_excel(writer, sheet_name="Block disagreements", index=False)
        for doc in results:
            stem = doc["files"]["ocr"].split(".")[0]
            df = pd.DataFrame(doc["current_baseline_diagnostic"]["per_code"]).T.reset_index(names="code")
            df.to_excel(writer, sheet_name=stem[:31], index=False)
    print(json_path)
    print(xlsx_path)
    for doc in results:
        print(doc["files"]["ocr"], json.dumps({
            "ocr_pair": doc["ocr_pair"],
            "annotated_reference": {k: v for k, v in doc["annotated_reference"].items()
                                    if not k.endswith("ids") and k != "per_code_support"},
            "current_baseline_diagnostic": {k: v for k, v in doc["current_baseline_diagnostic"].items()
                                             if k != "per_code" and not k.endswith("ids")},
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()

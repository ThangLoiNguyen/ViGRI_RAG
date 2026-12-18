"""Add paired block and target-quote audits to the retriever E2E report."""
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vigri.common import F_VALIDATION, ROOT, is_substring, parse_evidence, read_jsonl


def block_f1(truth, prediction):
    truth, prediction = set(truth), set(prediction)
    if not truth and not prediction:
        return 1.0
    if not truth or not prediction:
        return 0.0
    overlap = len(truth & prediction)
    return 2 * overlap / (len(truth) + len(prediction))


def summarize(report_path):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["protocol"]["generated_at"] = "2026-12-17"
    rows_by_id = {row["sample_id"]: row for row in read_jsonl(F_VALIDATION)}
    arm_data = {}
    no_review = {}
    for arm_name, arm in report["arms"].items():
        details = arm["details"]
        per_code = Counter()
        quote_total = quote_exact = 0
        invalid_quotes = []
        tp = fp = fn = em_correct = blocks = pending_n = pending_tp = pending_fp = 0
        for item in details:
            truth, predicted = set(item["truth_labels"]), set(item["predicted_labels"])
            pending = set(item.get("review_codes", []))
            if truth:
                blocks += 1
                em_correct += truth == (predicted | pending)
            tp += len(truth & (predicted | pending))
            fp += len((predicted | pending) - truth)
            fn += len(truth - (predicted | pending))
            pending_n += len(pending)
            pending_tp += len(truth & pending)
            pending_fp += len(pending - truth)
            for code in truth | predicted:
                per_code[(code, "tp")] += code in truth and code in predicted
                per_code[(code, "fp")] += code not in truth and code in predicted
                per_code[(code, "fn")] += code in truth and code not in predicted
            evidence = parse_evidence(item.get("evidence", ""))
            target = rows_by_id[item["sample_id"]]["target_text"]
            for code, quotes in evidence.items():
                for quote in quotes:
                    quote_total += 1
                    quote_is_exact = is_substring(quote, target)
                    quote_exact += quote_is_exact
                    if not quote_is_exact:
                        invalid_quotes.append({"sample_id": item["sample_id"], "code": code,
                                               "quote": quote[:200]})
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        no_review[arm_name] = {
            "policy": "counterfactual: accept every review_codes suggestion as a final label",
            "pending_codes": pending_n,
            "pending_true_positives": pending_tp,
            "pending_false_positives": pending_fp,
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0.0,
            "exact_match_disclosure_blocks": em_correct / blocks if blocks else 0.0,
            "exact_correct_blocks": em_correct,
            "disclosure_blocks": blocks,
        }
        arm_data[arm_name] = {
            "details": {item["sample_id"]: item for item in details},
            "per_code_counts": per_code,
            "quote_count": quote_total,
            "quote_exact_count": quote_exact,
            "invalid_quotes": invalid_quotes,
        }

    base, fused = arm_data["baseline_only"], arm_data["fused"]
    pairs = []
    for sample_id in report["protocol"]["sample_ids"]:
        b, f = base["details"][sample_id], fused["details"][sample_id]
        if b["truth_labels"]:
            b_f1 = block_f1(b["truth_labels"], b["predicted_labels"])
            f_f1 = block_f1(f["truth_labels"], f["predicted_labels"])
            pairs.append({"sample_id": sample_id, "baseline_f1": b_f1, "fused_f1": f_f1,
                          "outcome": "fused_win" if f_f1 > b_f1 else
                                     "baseline_win" if b_f1 > f_f1 else "tie"})
    report["paired_block_f1"] = {
        "disclosure_blocks": len(pairs),
        "baseline_only_wins": sum(row["outcome"] == "baseline_win" for row in pairs),
        "fused_wins": sum(row["outcome"] == "fused_win" for row in pairs),
        "ties": sum(row["outcome"] == "tie" for row in pairs),
        "details": pairs,
    }
    report["evidence_quote_audit"] = {
        name: {"quotes": arm["quote_count"], "exact_target_quotes": arm["quote_exact_count"],
               "exact_target_rate": arm["quote_exact_count"] / arm["quote_count"]
               if arm["quote_count"] else None,
               "invalid_quotes": arm["invalid_quotes"]}
        for name, arm in arm_data.items()
    }
    report["no_review_counterfactual"] = no_review
    report["per_code_final_counts"] = {
        name: {code: {key: arm["per_code_counts"][(code, key)] for key in ("tp", "fp", "fn")}
               for code in sorted({code for code, _ in arm["per_code_counts"]})}
        for name, arm in arm_data.items()
    }

    def pct(value):
        return f"{100 * value:.1f}%"

    lines = [
        "# Retriever end-to-end ablation — 2026-12-17",
        "",
        "## Protocol",
        "",
        f"- Frozen validation cohort: {len(report['protocol']['sample_ids'])} blocks, "
        "36 disclosure blocks, four companies.",
        "- Same model, prompt template, evidence gate, postprocessor and environment threshold.",
        f"- Baseline-only candidate policy: {report['protocol']['candidate_policy_baseline_only']}.",
        "- Fused candidate policy: current hierarchical retriever plus baseline additions.",
        "- Train + calibration knowledge only; test split not used.",
        "",
        "## Results",
        "",
        "| Metric | Baseline-only candidates | Fused candidates | Change (percentage points) |",
        "|---|---:|---:|---:|",
    ]
    for key, fmt in (
        ("gold_code_candidate_recall", pct),
        ("all_gold_codes_present_block_rate", pct),
    ):
        b = report["arms"]["baseline_only"]["candidate_metrics"][key]
        f = report["arms"]["fused"]["candidate_metrics"][key]
        label = "Gold-code candidate recall" if key == "gold_code_candidate_recall" else \
                "All gold codes present in block"
        delta = f"{100 * (f-b):+.1f} pp"
        lines.append(f"| {label} | {fmt(b)} | {fmt(f)} | {delta} |")
    bm = report["arms"]["baseline_only"]["pipeline_metrics"]
    fm = report["arms"]["fused"]["pipeline_metrics"]
    for label, path, fmt in (
        ("Final micro precision", ("multilabel", "micro_precision"), pct),
        ("Final micro recall", ("multilabel", "micro_recall"), pct),
        ("Final micro F1", ("multilabel", "micro_f1"), pct),
        ("Disclosure exact match", ("multilabel", "exact_match_disclosure_blocks"), pct),
        ("Review rate", ("review_rate",), pct),
    ):
        def get(metric):
            value = metric
            for key in path:
                value = value[key] if isinstance(value, dict) else value
            return value
        b, f = get(bm), get(fm)
        delta = f"{100 * (f-b):+.1f} pp"
        lines.append(f"| {label} | {fmt(b)} | {fmt(f)} | {delta} |")
    lines += [
        "",
        "### Forced no-review counterfactual",
        "",
        "This assumes every code in `review_codes` is automatically accepted, without a human. It measures "
        "the cost of simply deleting the review state; it is not a proposed production policy.",
        "",
        "| Counterfactual metric | Baseline-only candidates | Fused candidates |",
        "|---|---:|---:|",
    ]
    for label, key in (("Pending code suggestions", "pending_codes"),
                       ("Pending true positives", "pending_true_positives"),
                       ("Pending false positives", "pending_false_positives")):
        lines.append(f"| {label} | {no_review['baseline_only'][key]} | {no_review['fused'][key]} |")
    for label, key in (("Forced-accept precision", "micro_precision"),
                       ("Forced-accept recall", "micro_recall"),
                       ("Forced-accept micro F1", "micro_f1"),
                       ("Forced-accept exact match", "exact_match_disclosure_blocks")):
        lines.append(f"| {label} | {pct(no_review['baseline_only'][key])} | "
                     f"{pct(no_review['fused'][key])} |")
    exact = report["paired_exact_match"]
    paired = report["paired_block_f1"]
    lines += [
        "",
        f"Exact-match paired outcomes: fused wins {exact['fused_wins']}, "
        f"baseline wins {exact['baseline_only_wins']}, ties {exact['ties']}.",
        f"Per-block F1 paired outcomes: fused wins {paired['fused_wins']}, "
        f"baseline wins {paired['baseline_only_wins']}, ties {paired['ties']}.",
        "",
        "## Stage diagnosis",
        "",
        "| Gold-code disposition | Baseline-only | Fused |",
        "|---|---:|---:|",
    ]
    bstage = bm["stage_diagnostics"]["gold_code_outcome_counts"]
    fstage = fm["stage_diagnostics"]["gold_code_outcome_counts"]
    for stage in sorted(set(bstage) | set(fstage)):
        lines.append(f"| {stage} | {bstage.get(stage, 0)} | {fstage.get(stage, 0)} |")
    b_candidates = report["arms"]["baseline_only"]["candidate_metrics"]["per_code"]
    f_candidates = report["arms"]["fused"]["candidate_metrics"]["per_code"]
    changed_codes = []
    for code in sorted(set(b_candidates) | set(f_candidates)):
        b = b_candidates.get(code, {"candidate_hits": 0, "support": 0})
        f = f_candidates.get(code, {"candidate_hits": 0, "support": 0})
        if (b["candidate_hits"], b["support"]) != (f["candidate_hits"], f["support"]):
            changed_codes.append(f"| {code} | {b['candidate_hits']}/{b['support']} | "
                                 f"{f['candidate_hits']}/{f['support']} |")
    lines += ["", "Candidate recall changed for these codes:", "",
              "| GRI code | Baseline-only | Fused |", "|---|---:|---:|"]
    lines.extend(changed_codes or ["| No per-code changes | — | — |"])
    lines += [
        "",
        "## Evidence quote audit",
        "",
        "This checks that emitted evidence quotes are exact substrings of the target block. "
        "It does not judge whether the quote semantically proves the assigned GRI code.",
        "",
        "| Arm | Exact target quotes / quotes | Rate |",
        "|---|---:|---:|",
    ]
    for name in ("baseline_only", "fused"):
        audit = report["evidence_quote_audit"][name]
        rate = audit["exact_target_rate"] or 0.0
        lines.append(f"| {name} | {audit['exact_target_quotes']}/{audit['quotes']} | {pct(rate)} |")
    lines += [
        "",
        "## Interpretation and limits",
        "",
        "This is a controlled, purposive 52-block validation cohort, not an estimate of production accuracy. "
        f"In this run, fused retrieval changed disclosure exact match by "
        f"{100 * (fm['multilabel']['exact_match_disclosure_blocks'] - bm['multilabel']['exact_match_disclosure_blocks']):+.1f} pp "
        f"and micro-F1 by {100 * (fm['multilabel']['micro_f1'] - bm['multilabel']['micro_f1']):+.1f} pp. "
        f"The paired exact-match counts ({exact['fused_wins']} fused wins, "
        f"{exact['baseline_only_wins']} baseline wins, {exact['ties']} ties) are too few to establish a "
        "stable production effect. Candidate coverage is intermediate; per-code support is small. "
        "Exact target quote matching is only a syntactic evidence check.",
        "The arms were run with isolated fresh cache namespaces. Model responses can still vary between "
        "identical temperature-0 requests; repeat prompt-hash runs and use a larger untouched holdout before "
        "claiming reliable unattended quality. Forced acceptance of review suggestions is unsafe at the "
        "measured precision shown above.",
        "",
        f"JSON details: `{report_path.name}`.",
        "",
    ]
    markdown_path = report_path.with_suffix(".md")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return markdown_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("report", nargs="?", default=str(
        ROOT / "reports" / "retriever_e2e_ablation_2026-12-17.json"))
    print(summarize(parser.parse_args().report))

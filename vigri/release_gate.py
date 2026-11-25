"""Release gate cho artifact benchmark; không đọc external interface holdout."""
import argparse
import json
from pathlib import Path

from vigri.common import ROOT


def _get(report, path):
    value = report
    for key in path.split("."):
        value = value[key]
    return float(value)


NON_REGRESSION = {
    "environment_f1": ("test.environment_filter.f1", 0.01),
    "environment_recall": ("test.environment_filter.recall", 0.01),
    "multilabel_micro_f1": ("test.multilabel_on_true_environmental.micro_f1", 0.01),
    "exact_match_disclosure": ("test.multilabel_on_true_environmental.exact_match_disclosure_blocks", 0.02),
    "fused_candidate_recall": ("test.candidate.fused_label_recall", 0.01),
}

READINESS_TARGETS = {
    "environment_f1": ("test.environment_filter.f1", 0.80),
    "environment_recall": ("test.environment_filter.recall", 0.85),
    "multilabel_micro_f1": ("test.multilabel_on_true_environmental.micro_f1", 0.60),
    "exact_match_disclosure": ("test.multilabel_on_true_environmental.exact_match_disclosure_blocks", 0.50),
    "fused_candidate_recall": ("test.candidate.fused_label_recall", 0.95),
}


def assess_release(candidate, reference):
    regression = {}
    for name, (path, tolerance) in NON_REGRESSION.items():
        current, previous = _get(candidate, path), _get(reference, path)
        regression[name] = {"candidate": current, "reference": previous, "delta": current - previous,
                            "tolerance": tolerance, "pass": current >= previous - tolerance}
    readiness = {}
    for name, (path, target) in READINESS_TARGETS.items():
        current = _get(candidate, path)
        readiness[name] = {"value": current, "target": target, "pass": current >= target}
    return {
        "non_regression_pass": all(item["pass"] for item in regression.values()),
        "readiness_pass": all(item["pass"] for item in readiness.values()),
        "regression_checks": regression,
        "readiness_checks": readiness,
        "policy": "non_regression_does_not_imply_production_readiness",
    }


def main():
    ap = argparse.ArgumentParser(description="So sánh benchmark candidate với reference đã khóa")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--reference", default=str(ROOT / "reports" / "baseline_report.json"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "release_gate_report.json"))
    a = ap.parse_args()
    candidate = json.loads(Path(a.candidate).read_text(encoding="utf-8"))
    reference = json.loads(Path(a.reference).read_text(encoding="utf-8"))
    report = assess_release(candidate, reference)
    dst = Path(a.out); dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Report:", dst)


if __name__ == "__main__":
    main()

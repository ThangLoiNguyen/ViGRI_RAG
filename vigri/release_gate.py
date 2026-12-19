"""Separate metric non-regression from operational readiness."""


def _metrics(report):
    test = report.get("test", {})
    env = test.get("environment_filter", {})
    multi = test.get("multilabel_on_true_environmental", {})
    candidate = test.get("candidate", {})
    return {
        "env_f1": float(env.get("f1", 0.0)),
        "env_recall": float(env.get("recall", 0.0)),
        "micro_f1": float(multi.get("micro_f1", 0.0)),
        "exact_match": float(multi.get("exact_match_disclosure_blocks", 0.0)),
        "candidate_recall": float(candidate.get("fused_label_recall", 0.0)),
    }


def assess_release(candidate_report, reference_report, tolerances=None, readiness=None):
    """Assess no material regression and minimum readiness independently.

    Tolerances/readiness are explicit fractions; defaults are conservative gates,
    not claims of a universal production standard.
    """
    tolerances = tolerances or {"env_f1": .01, "env_recall": .01, "micro_f1": .01,
                                "exact_match": .02, "candidate_recall": .01}
    readiness = readiness or {"env_f1": .85, "env_recall": .90, "micro_f1": .65,
                              "exact_match": .60, "candidate_recall": .98}
    current, reference = _metrics(candidate_report), _metrics(reference_report)
    regression = {key: current[key] + float(tolerances.get(key, 0.0)) >= reference[key]
                  for key in current}
    ready = {key: current[key] >= float(readiness.get(key, 0.0)) for key in current}
    return {"non_regression_pass": all(regression.values()),
            "readiness_pass": all(ready.values()),
            "candidate_metrics": current,
            "reference_metrics": reference,
            "non_regression_checks": regression,
            "readiness_checks": ready,
            "tolerances": dict(tolerances), "readiness_thresholds": dict(readiness)}

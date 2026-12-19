# Retriever end-to-end ablation — 2026-12-17

## Protocol

- Frozen validation cohort: 52 blocks, 36 disclosure blocks, four companies.
- Same model, prompt template, evidence gate, postprocessor and environment threshold.
- Baseline-only candidate policy: classifier scores >= 0.05; top-ranked up to 8 with parent-standard diversity.
- Fused candidate policy: current hierarchical retriever plus baseline additions.
- Train + calibration knowledge only; test split not used.

## Results

| Metric | Baseline-only candidates | Fused candidates | Change (percentage points) |
|---|---:|---:|---:|
| Gold-code candidate recall | 81.9% | 86.1% | +4.2 pp |
| All gold codes present in block | 66.7% | 72.2% | +5.6 pp |
| Final micro precision | 66.7% | 73.8% | +7.1 pp |
| Final micro recall | 36.1% | 43.1% | +6.9 pp |
| Final micro F1 | 46.8% | 54.4% | +7.5 pp |
| Disclosure exact match | 22.2% | 27.8% | +5.6 pp |
| Review rate | 73.1% | 73.1% | +0.0 pp |

### Forced no-review counterfactual

This assumes every code in `review_codes` is automatically accepted, without a human. It measures the cost of simply deleting the review state; it is not a proposed production policy.

| Counterfactual metric | Baseline-only candidates | Fused candidates |
|---|---:|---:|
| Pending code suggestions | 52 | 51 |
| Pending true positives | 24 | 19 |
| Pending false positives | 28 | 32 |
| Forced-accept precision | 54.9% | 53.8% |
| Forced-accept recall | 69.4% | 69.4% |
| Forced-accept micro F1 | 61.3% | 60.6% |
| Forced-accept exact match | 27.8% | 19.4% |

Exact-match paired outcomes: fused wins 3, baseline wins 1, ties 32.
Per-block F1 paired outcomes: fused wins 8, baseline wins 3, ties 25.

## Stage diagnosis

| Gold-code disposition | Baseline-only | Fused |
|---|---:|---:|
| environment_gate_miss | 2 | 2 |
| final_correct | 26 | 31 |
| llm_decision_miss | 9 | 11 |
| postprocessor_removed | 0 | 1 |
| retrieval_miss | 11 | 8 |
| review_pending | 24 | 19 |

Candidate recall changed for these codes:

| GRI code | Baseline-only | Fused |
|---|---:|---:|
| GRI 301-3 | 0/1 | 1/1 |
| GRI 303-4 | 1/2 | 2/2 |
| GRI 305-4 | 0/2 | 1/2 |

## Evidence quote audit

This checks that emitted evidence quotes are exact substrings of the target block. It does not judge whether the quote semantically proves the assigned GRI code.

| Arm | Exact target quotes / quotes | Rate |
|---|---:|---:|
| baseline_only | 43/43 | 100.0% |
| fused | 48/48 | 100.0% |

## Interpretation and limits

This is a controlled, purposive 52-block validation cohort, not an estimate of production accuracy. In this run, fused retrieval changed disclosure exact match by +5.6 pp and micro-F1 by +7.5 pp. The paired exact-match counts (3 fused wins, 1 baseline wins, 32 ties) are too few to establish a stable production effect. Candidate coverage is intermediate; per-code support is small. Exact target quote matching is only a syntactic evidence check.
The arms were run with isolated fresh cache namespaces. Model responses can still vary between identical temperature-0 requests; repeat prompt-hash runs and use a larger untouched holdout before claiming reliable unattended quality. Forced acceptance of review suggestions is unsafe at the measured precision shown above.

JSON details: `retriever_e2e_ablation_post_schema_2026-12-17.json`.

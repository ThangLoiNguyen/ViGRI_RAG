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
| Final micro precision | 71.1% | 70.8% | -0.3 pp |
| Final micro recall | 44.4% | 47.2% | +2.8 pp |
| Final micro F1 | 54.7% | 56.7% | +2.0 pp |
| Disclosure exact match | 25.0% | 25.0% | +0.0 pp |
| Review rate | 71.2% | 73.1% | +1.9 pp |

### Forced no-review counterfactual

This assumes every code in `review_codes` is automatically accepted, without a human. It measures the cost of simply deleting the review state; it is not a proposed production policy.

| Counterfactual metric | Baseline-only candidates | Fused candidates |
|---|---:|---:|
| Pending code suggestions | 39 | 42 |
| Pending true positives | 15 | 14 |
| Pending false positives | 24 | 28 |
| Forced-accept precision | 56.0% | 53.3% |
| Forced-accept recall | 65.3% | 66.7% |
| Forced-accept micro F1 | 60.3% | 59.3% |
| Forced-accept exact match | 22.2% | 19.4% |

Exact-match paired outcomes: fused wins 2, baseline wins 2, ties 32.
Per-block F1 paired outcomes: fused wins 7, baseline wins 4, ties 25.

## Stage diagnosis

| Gold-code disposition | Baseline-only | Fused |
|---|---:|---:|
| environment_gate_miss | 2 | 2 |
| final_correct | 32 | 34 |
| llm_decision_miss | 11 | 14 |
| postprocessor_removed | 1 | 0 |
| retrieval_miss | 11 | 8 |
| review_pending | 15 | 14 |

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
| baseline_only | 49/49 | 100.0% |
| fused | 51/51 | 100.0% |

## Interpretation and limits

This is a controlled, purposive 52-block validation cohort, not an estimate of production accuracy. Candidate coverage is an intermediate metric. Equal exact match means this run does not establish that retrieval improves exact document-level labeling, even if candidate recall or micro-F1 rises. Per-code support is small; use these results to choose the next validation experiment, not to claim automatic high accuracy. Exact target quote matching is only a syntactic evidence check.
One baseline-only cache miss for `MCH_2024_BCTN_block_000090` was re-inferred during report enrichment at temperature 0 and returned a different disclosure code from the first inference. The report uses the latest cached response; replicate exact prompt-hash runs before relying on small deltas.

JSON details: `retriever_e2e_ablation_2026-12-17.json`.

# ViGRI model quality iteration — 2026-12-16

## Goal and protocol

The product goal is high-accuracy final GRI labels without mandatory human review. No numerical acceptance threshold was supplied, so this report treats exact match, precision, recall, per-code support, and review disposition as separate gates. Development decisions use validation only. The company-held-out test set was not used in the experiments below.

## Existing release and baseline

- Corpus release: `official-2026-12-16-v2`.
- The adjudication final file has 35 decisions: 5 confirmed and 30 rejected. The release manifest records the approved annotations in the active corpus.
- Company assignment overlap is empty across train, validation, calibration, and test.
- Validation baseline from `baseline_report_2026-12-16_v2.json`: disclosure micro-F1 53.2%, supported macro-F1 22.2%, and exact match on disclosure blocks 48.0% (277 blocks).
- Candidate fused label recall on validation is 96.2%. This measures whether gold codes appear in candidate sets; it does not measure whether the LLM selects them.

## Iteration 1: threshold-only validation sweep

I refit the current TF-IDF/logistic baseline on train + calibration and swept one global disclosure threshold on validation. The sweep is diagnostic; it is not an independently validated production policy.

| Threshold | Precision | Recall | Micro-F1 | Exact match |
|---:|---:|---:|---:|---:|
| 0.50 | 41.2% | 60.9% | 49.1% | 53.4% |
| 0.65 | 53.3% | 48.9% | 51.0% | 46.2% |
| 0.70 | 61.1% | 46.5% | 52.8% | 45.5% |
| 0.80 | 68.1% | 37.8% | 48.6% | 36.5% |

The current per-code threshold policy in the baseline report scores micro-F1 53.2% and exact match 48.0%. Lowering the global threshold raises exact match on this validation set, but precision falls to 41.2%. Raising it to 0.80 increases precision only to 68.1%, while exact match falls to 36.5%. **No threshold tested gives a safe, high-accuracy operating point for automatic final output.** I therefore did not change the production threshold.

## Iteration 2: Gemma LLM cohort probe

The deterministic stratified selector returned five validation blocks covering eight GRI standard branches. This is a small diagnostic cohort, not a performance estimate.

- Model: `gemma4:e2b`; 5/5 structured responses; mean inference latency 80.8 seconds per call.
- Final disclosure micro-F1: 40.0%; recall: 27.3%; exact match: 20.0%; review rate: 80.0%.
- Raw LLM disclosure micro-F1 before evidence routing: 57.1%; raw exact match: 20.0%.
- Across gold code instances, 3 were final-correct, 3 were retained for review, 4 were absent from the raw LLM selection, and 1 was absent from candidates.

The results identify two separate remaining problems: the LLM misses codes that are already candidates, and the evidence gate sends many selected codes to review. Candidate coverage alone cannot solve either problem.

## Iteration 3: Qwen model probe — incomplete

I started `qwen3:8b` on the same deterministic five-block validation cohort. The first response took 523 seconds; the cohort was stopped after 1/5 blocks. No aggregate metric was produced, and this partial run must not be used to select a model.

On that one block, the raw output included the three gold labels but also proposed GRI 307-1 based on a general environmental-law compliance statement. That is a useful false-positive example, not evidence of comparative model quality. The latency also makes this model impractical for the current local inference setup without a faster serving environment.

## Root cause assessment

1. **Long-tail supervision is insufficient.** The current training split has only 2 positive examples each for GRI 302-2 and GRI 302-5; validation has zero positives for either. GRI 304-3 has 4 train positives and 1 validation positive. These supports cannot establish reliable automatic behavior for rare codes.
2. **Final code selection is weaker than candidate generation.** Validation fused candidate recall is 96.2%, while baseline final-label micro-F1 is 53.2%. In the small Gemma probe, four gold codes were omitted despite being in the candidate set.
3. **Evidence routing is a substantial bottleneck for the no-review product goal.** In the Gemma probe, 3 gold code instances remained pending review. Removing the review state without improving the evidence decision would convert unresolved cases into unverified final labels.
4. **Threshold tuning cannot close the gap.** The validation sweep shows a direct precision/recall/exact-match trade-off rather than a threshold that makes current predictions reliable enough for unattended use.
5. **Model size alone is not a demonstrated solution.** The single Qwen response is incomplete evidence and took nearly nine minutes. The existing paired prompt study also found no final micro-F1 or exact-match gain from prompt enrichment.

## Self-review and checks

- `.venv\\Scripts\\python.exe -m pytest -q`: **55 passed** after the GRI 307-1 evidence-cue correction.
- `git diff --check`: passed; only line-ending warnings were emitted.
- The validation threshold sweep and Gemma probe used validation data only.
- The Qwen cohort is incomplete and excluded from aggregate comparisons.
- An initial multi-variant offline fit did not retain its output; no result from that run is used or reported.
- No production model, threshold, or review policy was changed in this iteration because no candidate demonstrated a safe improvement.

## Iteration 4: GRI 307-1 evidence-cue precision correction

The first Qwen probe proposed GRI 307-1 from a general environmental-compliance statement. The canonical runtime card had broad inclusion cues for generic compliance and environmental permits, even though its definition requires significant penalties, non-monetary sanctions, dispute cases, or an explicit statement that violations were not identified. I removed the generic-compliance and permit cues and aligned the remaining cues with those reportable cases.

Validation found two positive GRI 307-1 examples that state the company did not violate environmental requirements. I added the explicit wording variant to retain both. The deterministic evidence gate now rejects the generic “tuân thủ tất cả quy định” example and accepts both validation positives, an explicit no-violation statement, and an environmental-penalty example. The regression suite covers these cases.

This is a narrow evidence-gate correction. I did not rerun end-to-end LLM metrics, so it does not establish a measured increase in model precision, exact match, or unattended accuracy. Full suite: **55 passed**; `git diff --check` passed with existing line-ending warnings.

## Iteration 5: paired pipeline-stage diagnosis and unattended-output counterfactual

I joined the existing frozen validation artifacts by sample ID and analyzed the 52-block paired cohort (36 disclosure blocks). No test records were used.

| Gold-code disposition across the 36 disclosure blocks | Count / 72 gold code instances |
|---|---:|
| Present in final disclosure output | 27 |
| Selected by LLM but retained for review | 19 |
| Omitted by LLM despite candidate availability | 15 |
| Missing from candidates | 8 |
| Filtered before LLM by environment gate | 2 |
| Removed by postprocessor | 1 |

The fusion candidate set contained every gold code in 26/36 disclosure blocks (72.2%); its label recall on this cohort was 62/72 (86.1%). The 96.2% fused-label recall from the full validation split is a different aggregate and must not be conflated with the selected paired cohort. Retrieval is useful, but only 8/72 gold-code instances in this cohort were lost at candidate generation; LLM omission and review disposition account for more of the missing final labels.

On the same 36 disclosure blocks, a refit of the frozen baseline using train plus calibration achieved micro precision 76.2%, recall 22.2%, F1 34.4%, and exact match 11.1%. The paired legacy RAG+LLM final output achieved 75.0% precision, 37.5% recall, F1 50.0%, and exact match 8.3%. This suggests the LLM path recovers more label instances than the baseline on this purposive cohort, but neither has adequate exact-match performance. The paired prompt experiment compared prompt variants with identical fused candidate sets; it did not isolate retriever's downstream causal contribution versus baseline-only candidates.

As a no-review counterfactual, raw LLM output before evidence routing has precision 48.8%, recall 58.3%, micro-F1 53.2%, and exact match 19.4% on the same cohort. Removing the review/evidence disposition would therefore expose a high false-positive rate and still produce exact labels on fewer than one in five disclosure blocks. This does not meet the unattended-output goal.

Per-label validation results also show mixed retriever behavior: fusion recall is 100% for GRI 302-4 (15 positives), 88% for GRI 305-5 (8), 40% for GRI 302-3 (5), and 0% for GRI 301-1 (3) and GRI 305-7 (2). Very small supports make the last results diagnostic rather than stable estimates. The test-set examples in the older retriever report were not used to change policy.

**Decision for this loop:** no candidate-policy or auto-accept code change is justified from these artifacts. Changing candidate limits cannot recover the larger LLM omission/review losses, and bypassing review materially reduces precision. The next experiment should be a fixed-ID paired downstream ablation of baseline-only versus fused candidates, followed by a controlled evidence-routing ablation on the same IDs. Run it on validation with fresh cache namespaces and compare precision, recall, exact match, per-label outcomes, and review rate before touching test once for final confirmation.

## Next improvement loop

1. Build a larger expert-confirmed validation set for rare codes and common confusions, with company separation preserved. Prioritize codes that have too few positives to support a reliable threshold or classifier.
2. Run a paired, fixed-ID LLM comparison on a representative validation cohort with explicit attribution for candidate miss, LLM omission, evidence-routing review, and accepted final code. Choose a model only if end-to-end precision, recall, and exact match improve together and latency is workable.
3. Improve the evidence assessment for confusing pairs such as GRI 305-1 versus GRI 307-1 using source-grounded counterexamples; do not accept broad environmental compliance language as evidence for a code that requires a specific disclosure.
4. Re-run the frozen company-held-out test once after a model and policy are selected on validation. Do not use test results to iterate.

**Status: target not met.** Current evidence does not support removing review or claiming high-accuracy unattended output.

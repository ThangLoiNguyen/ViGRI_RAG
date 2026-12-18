# Expert ML/RAG improvement iteration — 2026-12-18

## Scope and release boundary

- Active corpus: `official-2026-12-16-v2`; no source workbook, expert label, taxonomy, or split assignment was changed.
- The current company-held-out test was not loaded in the new CV run. Historical test-based candidate confirmations remain part of the project history, so the existing test should not be treated as pristine for new model selection.
- Existing reports were retained. The new CV result and current-corpus quality report have separate, explicit provenance.

## Corrections implemented

### Grouped cross-validation and zero-shot scoring

`vigri.cross_validate` now reads only train and calibration records. It applies thresholds already selected on the disjoint validation split, excludes validation/test rows from CV folds, and reports fold progress. Retrieval scoring is optional because a separate retrieval ablation already exists and computing it in every classifier fold made the diagnostic needlessly expensive.

The earlier CV code silently removed gold codes absent from a fold model's class list before computing multilabel metrics. That hid zero-shot misses and could inflate fold scores. CV now uses the complete development-vocabulary for scoring, assigns no predictions to codes absent from that fold's model, counts their gold instances as false negatives, and lists unseen held-out codes per fold. A regression test covers this case.

### Corpus-quality report provenance

`data/processed/data_quality_report.json` was stamped `official-2026-12-15-v1` while the active corpus had advanced to `official-2026-12-16-v2`. The counts happened to match, but its release identity was stale. The report was recomputed from the active compressed sample corpus and now records sample, taxonomy, and canonical-library hashes. The quality builder continues to emit those hashes after corpus rebuilds, and the project-results report refuses mismatched quality or baseline artifacts.

## New measured result: development-only 3-fold company GroupKFold

Each fold held out entire companies; folds used 10–12 companies for training and held out 4–6. Validation provided the frozen thresholds; test and validation records were not included in fold data. This is a classifier-only stability diagnostic, not an LLM end-to-end benchmark and not a replacement for final test reporting.

| Fold | Held-out companies | Micro precision | Micro recall | Micro-F1 | Supported macro-F1 | Disclosure exact match | Gold codes absent from fold model |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | BAF, NKG, QNS, SBT | 55.7% | 43.2% | 48.7% | 27.4% | 38.7% | — |
| 2 | DPM, HPG, NTP, SAB, TLG, VCS | 64.8% | 36.0% | 46.3% | 22.6% | 33.9% | 301-3, 302-5, 306-5 |
| 3 | DBC, DQC, PAN, PLX, TNG, VGT | 45.6% | 47.0% | 46.3% | 20.8% | 39.1% | 302-2, 302-5, 304-3 |
| Mean | — | — | — | **47.1%** | **23.6%** | **37.2%** | — |

Across folds, micro-F1 standard deviation was 1.1 percentage points; supported macro-F1 ranged from 20.8% to 27.4%. The low macro-F1 and repeated unseen rare codes show that aggregate micro-F1 hides weak per-code performance. The full per-label and per-fold results are in `group_cv_development_only_2026-12-18.json`.

The 47.1% CV micro-F1 is below the historical test result of 54.4%, but the protocols are not directly comparable: each CV fold trains on fewer companies/records than the final benchmark model, and the existing test has been used in later candidate confirmations. Do not interpret this gap as a fresh unbiased estimate of test degradation.

## Current corpus-quality audit

The rebuilt `official-2026-12-16-v2` quality report covers 140,029 blocks from 109 source files / documents across 24 companies, with 2,009 disclosure blocks and 2,528 code occurrences. It records 539 paragraph targets longer than five sentences and 3 evidence spans not found in their target text. These are concrete corpus-quality problems: long blocks dilute the signal for block-level classification; evidence mismatches undermine evidence-gated decisions. They should be audited against the existing workbooks and corrected only through the established expert-label process, not by silently changing training labels.

There are 28 observed codes in the corpus versus 32 taxonomy codes. Codes with only 2 positive examples (302-2 and 302-5) are particularly fragile. The new CV confirms the practical consequence: 302-5 is unseen in two fold models; 302-2 and 304-3 are unseen in another. Fixed data cannot support a reliable supervised claim for codes with no positive examples.

## What remains blocked by evidence, not implementation

- The current Logistic Regression + TF-IDF default remains C=4 word+char. Earlier C=1 and word-only candidates did not improve the held-out results; they remain rejected experiments.
- Retriever coverage remains an intermediate metric. In the separate 52-block LLM validation cohort, forced acceptance of pending proposals achieved 53.8% precision and 19.4% exact match. That evidence does not justify disabling the pending/review safeguards.
- Exact quote matching proves a quote occurs in a target; it does not prove semantic support for a GRI code. A semantic entailment audit and broader frozen company-held-out LLM cohort remain necessary before relaxing the evidence gate.
- For an unattended system, codes/classes that fail a predeclared precision and support gate must abstain or return no code. The fixed corpus does not justify forcing a positive label for every case while claiming high accuracy.

## Verification

- Full tests: **62 passed**.
- `py_compile`: passed for changed Python modules, scripts, and tests.
- `git diff --check`: passed; only existing line-ending normalization notices remain.
- Active-corpus quality audit: completed and verified release/hash metadata.
- GroupKFold: completed 3/3 folds; test rows were not loaded; zero-shot labels were retained in scoring.

## Final reporting-integrity correction

The report builder previously hard-coded a stale “55 tests passed” status and rewrote the dated `project_results_2026-12-16.md` with content generated on a later date. This overwrote a historical report that other project notes still identified as release-v1 evidence. The 16 December artifact has been restored from version control; the builder now creates a date-stamped report and does not claim a test run it did not perform. The new current summary is `project_results_2026-12-18.md`.

Ollama availability check on 2026-12-18 failed at `http://localhost:11434`; no new LLM inference was run. The current LLM numbers remain historical/pilot evidence and are not a fresh validation of the active runtime.

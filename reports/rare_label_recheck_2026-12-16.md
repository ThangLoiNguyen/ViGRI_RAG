# Rare label adjudication and retrieval recheck — 2026-12-16

## Scope and protocol

- Applied the 35 decisions in `rare_label_adjudication_final_2026-12-16.csv` to queue statuses using the pair `(sample_id, gri_code)`. One block (`PAN_2023_BCTN_block_000937`) had two candidate codes, so matching by sample ID alone would overwrite one decision.
- Queue outcome: 5 confirmed and 30 rejected. For GRI 304-3 specifically, 3 of 10 suggestions were confirmed and 7 rejected. These are review yields from this train-only keyword queue, not estimates of model precision or recall.
- Refit the baseline and retrieval evaluation on the current corpus. The fixed company split remains disjoint; policy selection uses validation, and the test split is used only for the final metrics.
- Recorded the adjudicated corpus as `official-2026-12-16-v2`; company assignments remain frozen from v1.

## GRI 304-3 review

The three confirmed PAN blocks describe habitat restoration with project, location, area or restoration outcome evidence. The seven rejected SBT suggestions were broad goals, strategies, or tree-planting plans without a specific restored/protected habitat area and status. `PAN_2024_BCTN_block_001428` is confirmed as 304-3 only; its adjudication explicitly says it does not describe biodiversity impacts sufficiently for 304-2.

## Candidate retrieval results

| Measure | Validation | Company-held-out test |
|---|---:|---:|
| Baseline candidate label recall | 86.96% | 89.54% |
| Fused candidate label recall | 96.20% | 97.43% |
| Retriever-rescued baseline misses | 25 / 48 (52.1%) | 26 / 57 (45.6%) |
| Mean candidate count (cap 8) | 6.75 | 6.76 |

On test, fusion adds 7.89 percentage points of candidate label recall over the baseline proposal. This measures whether the gold code is available to downstream classification; it does not measure whether the final classifier or LLM selects it correctly.

### GRI 304-3 on test

- Support: 6 gold labels; current training support: 4.
- Baseline classifier: precision 0%, recall 0%, F1 0% at the selected threshold.
- Retriever and fused candidate set: 6/6 labels present (100% candidate recall).
- The retriever therefore supplies 304-3 to downstream classification where the baseline misses it, but final prediction quality remains weak. This is the clearest actionable result from the adjudication update.

The support is small, so the 100% candidate recall should be treated as promising evidence for this held-out cohort, not a stable generalization estimate. It does not establish improved end-to-end accuracy.

## Next steps

1. Keep retrieved 304-3 in the downstream candidate set and require the LLM or reviewer to use the cited block evidence before assigning it.
2. Add more expert-confirmed 304-3 training examples and hard negatives from generic tree planting, biodiversity strategy, and restoration goals.
3. Evaluate downstream LLM selection on a locked, company-held-out sample with paired baseline-only versus baseline-plus-retriever candidates. Report candidate recall separately from final label precision/recall.
4. Continue investigating weak retrieval rescue for GRI 303-5 and 305-5; test rescue rates were 25.0% and 23.1% of baseline misses, respectively.

## Self-check

- The five confirmed decisions are present in the canonical source workbooks and current split artifacts; the queue reflects all 35 decisions.
- The updated 001428 evidence is a substring of the block text and its canonical label is `GRI 304-3` only.
- `python -m vigri.evaluate --out reports/rare_label_recheck_2026-12-16.json` completed on the current corpus.
- `.venv\Scripts\python.exe -m pytest -q`: 53 passed.
- The corpus builder still reports three evidence-not-in-target warnings elsewhere in the corpus; none of the five recently confirmed records failed the targeted evidence check.


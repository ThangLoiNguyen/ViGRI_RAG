# GRI 304-3 improvement implementation — 2026-12-16

## Changes

- Added adjudicated `REJECTED` rows from `data/qa/rare_label_adjudication_queue_2026-12-16.csv` as code-specific hard-negative KB cards. Only `source_split=train` rows are eligible. Each row must match its source block text, and a rejected code present in canonical labels raises an error. The queue does not add or change positive labels.
- Updated the knowledge cache version/key so queue edits invalidate stale KB caches.
- Updated the 304-3 candidate guidance: require a named/identifiable habitat area and evidence that restoration is complete or that protection/active management is in place. Generic biodiversity aims and planting plans alone are insufficient. The guidance explicitly allows 304-2 alongside 304-3 when the same target describes a biodiversity impact.
- When a candidate has an expert-adjudicated negative, the prompt now prefers the nearest such negative and includes its adjudication reason.
- Added focused tests for train-only queue ingestion and prompt guidance.

## Verification

- Queue ingestion rebuilt the knowledge pool and loaded 30 expert hard negatives: 15 for 302-2, 7 for 304-3, 1 for 304-1, 1 for 304-4, and 6 for 305-6. The 304-3 negatives are the seven adjudicated SBT rows. All are sourced from the train-only queue and match canonical training records.
- Focused tests: 2 passed.
- Full suite: `.venv\Scripts\python.exe -m pytest -q` — **55 passed**.
- The previous locked test cohort remains the reference: 6/6 positives had 304-3 in the fused candidate list, versus 0/6 in baseline-only; the legacy LLM final output assigned 304-3 in 0/6 cases and produced no 304-3 false positives among five 304-2-only controls.

## LLM follow-up status

A same-candidate follow-up was launched on the same 11 company-held-out test blocks using the updated prompt and expert negatives, with a fresh arm cache. Ollama did not complete the first structured response within the 900-second request timeout, and no improved-arm result artifact was written. The follow-up therefore provides **no evidence yet** that LLM final recall or precision improved. The candidate retrieval result and prior legacy LLM result remain the only measured outcomes.

The follow-up runner is `scripts/evaluate_3043_candidate_ablation.py`; its output target is `reports/llm_candidate_ablation_3043_improved_2026-12-16.json`. Retry after checking Ollama/model responsiveness. Do not interpret the code change or passing unit tests as an end-to-end model-quality gain.

## Review notes

- The new hard negatives teach the model which reviewed examples were rejected; they do not serve as proof that every similar block must be rejected.
- The stronger 304-3 instruction can reduce false positives but may also suppress valid short disclosures that omit area or status. Review these cases and broaden evidence rules only from adjudicated examples.
- Candidate recall remains distinct from final LLM classification quality. The held-out 304-3 support is only six blocks, so even a completed rerun would be a targeted diagnostic, not a robust population estimate.

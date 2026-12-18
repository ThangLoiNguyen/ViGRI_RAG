# ViGRI label-pipeline correction report — 2026-12-17

## What was found

The frozen paired-validation artifacts contain 42 cached raw responses per candidate arm. Although each response had the expected total number of assessment rows, candidate coverage was not one-to-one:

| Arm | Responses inspected | Missing candidate assessments | Duplicate candidate codes | Duplicate groups containing `SUPPORTED` |
|---|---:|---:|---:|---:|
| Fused | 42 | 8 | 6 | 3 |
| Baseline-only | 42 | 9 | 5 | 2 |

Duplicate groups in this cache did not contain conflicting statuses, but some repeated candidates were marked `SUPPORTED`. The old normalizer silently overwrote earlier rows, so an ambiguous response could influence automatic acceptance and missing candidates were not represented explicitly.

## Corrections made

1. `validated_candidate_assessments` now initializes every allowed candidate as missing/`INSUFFICIENT`. Duplicate candidate rows are marked ambiguous/`INSUFFICIENT`, their evidence is discarded, and diagnostics are attached to review issues. Legacy list-shaped cached responses remain readable.
2. New model outputs use `candidate_assessments` as an object keyed by candidate code. The schema requires every candidate key and rejects extra keys, preventing duplicate codes from displacing a candidate under normal structured decoding.
3. `extract_json` now rejects duplicate JSON object keys at every nesting level instead of silently keeping the last value.
4. Regression tests cover missing rows, duplicated rows, keyed and legacy formats, duplicate JSON keys, and schema rejection of missing/extra candidates.

## Verification

- `.venv\\Scripts\\python.exe -m pytest -q`: **58 passed**.
- `py_compile` for `vigri/label_excel.py` and `vigri/llm.py`: passed.
- JSON Schema validator check: a complete keyed assessment object passed; missing and extra candidate keys failed as intended.
- `git diff --check`: passed, with existing line-ending warnings in unrelated changed files.

## Post-fix end-to-end status and limits

Ollama became available and the paired frozen cohort was rerun after the schema/parser changes, using isolated fresh cache namespaces for baseline-only and fused candidates. The post-fix run inspected 42 model response records per arm; keyed assessments were complete for the allowed candidates and contained no extra keys. One structured-output response per arm was truncated and retried successfully; neither arm fell back after retry.

On the 36 disclosure blocks, fused versus baseline-only measured candidate recall 86.1% vs 81.9%, micro-F1 54.4% vs 46.8%, exact match 27.8% vs 22.2%, and review rate 73.1% vs 73.1%. Paired exact-match outcomes were 3 fused wins, 1 baseline win, and 32 ties; paired block-F1 outcomes were 8 wins, 3 losses, and 25 ties. This is a small purposive cohort and does not establish a stable production gain. The stage audit also shows fused retrieval reduced retrieval misses (8 vs 11) while LLM decision misses increased (11 vs 9), so selection/decision quality remains a material bottleneck.

The unattended target is not met. Automatically accepting all pending suggestions yields precision 53.8% for fused and 54.9% for baseline-only; fused exact match falls to 19.4%. Evidence quote checks were exact substring checks only and do not establish that the quote semantically supports the code. Do not disable review based on this run.

Full paired metrics and protocol: `retriever_e2e_ablation_post_schema_2026-12-17.md` and `.json`. The next validation should repeat identical prompt/model/schema fingerprints to measure output variance, expand a frozen representative validation cohort, and conduct a semantic code-evidence audit. Keep the held-out test split untouched.

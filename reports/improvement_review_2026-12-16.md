# ViGRI_RAG improvement review — 2026-12-16

## Work completed

- Re-ran the baseline evaluator against the current canonical corpus and wrote `baseline_report_2026-12-16_v2.json`.
- Confirmed the corpus release is `official-2026-12-16-v2`; samples, taxonomy, and GRI library SHA-256 values are recorded in the artifact.
- Confirmed company-group split overlap is empty. Threshold selection uses validation, calibration uses the calibration split, and the test split is not used for tuning.
- Ran `.venv\Scripts\python.exe -m pytest -q`: **55 passed**.
- Started the paired 304-3 LLM follow-up using the existing fixed test cohort and fresh cache. The first block completed after several minutes; the second did not complete within the practical run window. The run was stopped before producing a complete paired result. The JSON output is marked incomplete and must not be cited as a metric.

## Current v2 baseline results

| Metric | Company-held-out test |
|---|---:|
| ENV precision / recall / F1 / F2 | 75.3% / 84.6% / 79.7% / 82.5% |
| Disclosure micro precision / recall / F1 | 53.3% / 55.6% / 54.4% |
| Supported disclosure macro-F1 | 34.9% |
| Exact match on disclosure blocks | 48.8% (212/434) |
| Baseline candidate label recall | 89.5% |
| Retriever candidate label recall | 86.2% |
| Fused candidate label recall | 97.4% |
| Gold labels rescued among baseline misses | 26/57 (45.6%) |
| Mean fused candidates | 6.76, maximum 8 |

Candidate metrics are coverage of gold labels in the downstream candidate set; they are not final classification metrics. The fusion reaches 96.8% all-label recall, while exact match remains below 50%, so candidate coverage is not the remaining quality bottleneck by itself.

## Comparison with the prior report

The older `project_results_2026-12-16.md` and `baseline_report.json` describe release v1. The v2 test results are not directly interchangeable with v1 because the adjudicated training corpus and taxonomy hashes changed. The v2 evaluator completed successfully with fixed company assignments and no test tuning. Keep the v1 artifact for historical reporting and use the new v2 artifact for current baseline claims.

## 304-3 follow-up status

The historical paired cohort still shows that retrieval adds the 304-3 code to candidates for six positives, while the legacy final LLM output assigned it in 0/6 positives. The attempted updated-prompt/hard-negative follow-up did not finish, so it supplies no evidence of end-to-end gain. Do not infer quality change from queue ingestion, prompt changes, or passing unit tests.

The inference runtime on this machine was very slow: one response required several minutes, so the run was stopped before a complete pairwise comparison. The existing artifact `llm_candidate_ablation_3043_improved_2026-12-16.json` is incomplete and is retained for traceability; only its completed-block trace may be inspected, not treated as an aggregate result.

## Self-review and next actions

1. Use `baseline_report_2026-12-16_v2.json` as the current baseline artifact and update any thesis/report tables that still present v1 as current.
2. The enriched prompt variant has since been removed from the runtime and UI after the broad paired validation showed no gain in final micro-F1 or exact match. Reopen it only in an isolated experiment if a new, specific hypothesis justifies another comparison.
3. After any accepted adjudications or modeling changes, create a new immutable release and rerun the same baseline protocol before comparing versions.
4. Keep the 304-3 hard negatives limited to train-split expert decisions. Do not promote keyword queue suggestions directly to labels.

## Workspace cleanup status

- Reviewed the Git status and identified Python/pytest caches, historical experiment caches, user data, current reports, and generated output workbooks.
- Kept the historical experiment caches, QA/workbook data, `outputs/`, and the incomplete 304-3 trace because they support reproducibility or are user/project artifacts.
- The automatic action review blocked recursive deletion of `.pytest_cache` and `__pycache__` directories. Those transient cache folders remain; no alternate deletion method was used.
- No application code refactor was made. The requested broad cleanup needs a reviewed, explicit inventory before removing any untracked or historical project files.

No production readiness claim is made from this work. The baseline run and unit tests validate the current artifact and code path; the incomplete LLM ablation remains an open experiment.

## Prompt variant cleanup

- Removed the enriched prompt switch from the Streamlit UI and CLI, and removed the variant branches from the prompt builder and LLM evaluator.
- Removed the paired prompt experiment runner and its tests for the retired runtime option; paired-validation reports and raw result artifacts remain as historical evidence.
- Kept the prompt guidance already used by the single runtime prompt, including the 304-3 evidence criteria, expert-adjudicated hard negatives, and contrasts loaded from the knowledge base.
- Verification after this cleanup: `.venv\Scripts\python.exe -m pytest -q` — **53 passed**. CLI help no longer lists a prompt variant option.

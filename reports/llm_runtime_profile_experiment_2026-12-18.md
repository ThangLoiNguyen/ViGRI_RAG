# Ollama runtime profile and local LLM comparison — 2026-12-18

## What changed

- Added optional Ollama runtime configuration for `think` and bounded request timeout. Existing calls keep the prior defaults.
- Included runtime configuration in the response cache fingerprint and bumped the runtime contract. A response generated with thinking off cannot be reused for a thinking-on request, or vice versa.
- Added a runtime profile parameter through `label_block` and the validation evaluator.
- Extended the local model screen to checkpoint its report, set per-request timeouts, and optionally disable thinking. The Qwen profile was applied only to the isolated experiment.

## Evaluation protocol

- Compared `gemma4:e2b` (existing successful run) with `qwen3.5:4b` using `think=false` on the same frozen eight-block rare-label cohort from validation.
- Candidate lists, prompt, schema, evidence gate, postprocessor, and environment threshold were held constant. Test was not loaded.
- The Qwen run used an isolated cache with the runtime profile included in cache metadata. One of the eight rows was filtered before model inference; seven reached Ollama.
- This is a small, purposively selected screen, not an unbiased performance estimate.

## Results

| Model/profile | Final micro-P | Final micro-R | Final micro-F1 | Exact match | Candidate recall | Review rate | Mean latency per LLM call |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma4:e2b, existing profile | 72.7% | 50.0% | **59.3%** | 25.0% (2/8) | 81.3% | 75.0% | 123.3 s |
| Qwen3.5:4b, `think=false` | 100.0% | 25.0% | **40.0%** | 25.0% (2/8) | 81.3% | 75.0% | 151.0 s |

Qwen produced fewer false positives in this small cohort, but recovered only 4 of 16 gold codes in its final labels versus Gemma's 8. Qwen had five gold-code LLM decision misses, four pending gold-code suggestions, and two candidate retrieval misses. Gemma had one LLM decision miss, four pending gold-code suggestions, and two candidate retrieval misses. Both had the same exact-match rate and review-block rate. One Qwen structured request timed out and used the existing retry path; one Gemma result in the source cohort also had an output truncation/retry event.

The one-block smoke was also paired: both models had zero exact match. Qwen micro-F1 was 0.40 versus Gemma 0.33, but Qwen took 322.9 seconds on that row including a timeout and retry. The eight-block cohort is the more useful comparison and does not support replacing Gemma.

## Decision and bottleneck diagnosis

- Keep Gemma as the active local model; do not switch to Qwen3.5 based on this experiment.
- Do not disable the review gate. Qwen's 100% final precision in this cohort came with only 25% recall and the same 25% exact match; its forced-accept precision was 66.7% with 50% recall. That does not meet the unattended full-coverage goal.
- Candidate recall was identical between models, so the observed gap is downstream of retrieval: LLM selection and evidence-gate decisions. The two retrieval misses remain a separate ceiling neither model can fix.
- Latency and structured-output reliability remain production bottlenecks. Disabling thinking did not make the Qwen run clearly faster or more complete.
- This does not establish population-level superiority of Gemma either. The cohort is small, rare-label-balanced, and from four validation companies.

## Verification and artifacts

- Full test suite: **63 passed**.
- `py_compile`: passed for modified runtime, evaluator, screen script, and tests.
- `reports/qwen35_thinkoff_smoke_2026-12-18.json`: one-block runtime smoke.
- `reports/qwen35_thinkoff_rare8_2026-12-18.json`: paired eight-block model comparison and per-block outcomes.
- `outputs/experiments/qwen35_thinkoff_smoke_2026-12-18/qwen3.5_4b/`: isolated response cache and prompts.

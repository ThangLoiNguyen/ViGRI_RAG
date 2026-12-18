# Local LLM comparison — ViGRI screening — 2026-12-17

## Decision

`gemma4:e2b` remains the only locally tested model with a completed post-schema ViGRI result. It is the current validated choice, but these results do not prove it is the most accurate local model. `qwen3.5:4b` could not produce a valid response under the current ViGRI output/context budget in the first screened block; its retry was stopped before a complete comparison. `qwen3:8b` was also started, then interrupted before the first block completed because inference was still running after several minutes. Neither challenger has accuracy metrics.

## Fixed screening protocol

- Eight disclosure blocks selected greedily for rare-code coverage from the frozen 52-block validation cohort; the eight blocks cover 16 GRI codes across four companies.
- Same fused retriever candidates, prompt, output schema, evidence gate, postprocessor, and 16,384-token context configuration.
- No test split data used.
- Gemma metrics below are sliced from its completed fresh-cache, full-cohort post-schema run. Challenger cache was isolated.

## Measured Gemma4:e2b subset

| Metric | Result |
|---|---:|
| Candidate recall | 81.3% (13/16 codes) |
| Final micro precision | 72.7% |
| Final micro recall | 50.0% |
| Final micro F1 | 59.3% |
| Disclosure exact match | 25.0% (2/8 blocks) |
| Mean latency | 123.3 seconds per block |
| Review suggestions | 9 across 8 blocks; 4 correct and 5 false positives |

This eight-block slice is a screening result, not an independent accuracy estimate. The full post-schema 52-block paired report remains the stronger Gemma evidence.

## Challenger runtime results

### Qwen3.5:4b

- Downloaded locally; Ollama loaded it at approximately 4.2 GB runtime size, using about 3.1 GB of the 4 GB GPU memory and sharing compute between CPU and GPU.
- The first block, `MCH_2024_BCTN_block_000090`, returned an output/context truncation (`done_reason=length`) at the configured 4,096-token generation cap. The pipeline started its retry; the retry was stopped before it completed.
- No valid prediction was available to score. This is a runtime/structured-output compatibility failure, not a measured label error.

### Qwen3:8b

- Present locally before this comparison. A 52-block run was started, but inference had not completed its first block after several minutes; it was stopped before any comparable output was produced.
- No accuracy metric was calculated. Its measured loading footprint was about 7.8 GB, with CPU/GPU offload; it is operationally heavy for this 16 GB RAM / 4 GB VRAM machine.

## Recommendation

Keep `gemma4:e2b` as the active local model for now because it is the only option with completed ViGRI evaluation under the current schema. Do not label it the accuracy winner yet. First make a Qwen-specific structured-output configuration that avoids long reasoning/truncation without changing candidate/gate logic, then rerun the same frozen screening cohort. If it completes, compare paired block outcomes; only the leading model should receive a full 36-disclosure-block validation run. Keep the held-out test split untouched.

## Reproducibility artifacts

- Evaluation harness: `scripts/evaluate_local_model_comparison.py`.
- Existing Gemma source run: `reports/retriever_e2e_ablation_post_schema_2026-12-17.json`.
- Challenger request prompts retained under `reports/local_model_screen_2026-12-17_cache/` for diagnosis; no challenger response was cached.

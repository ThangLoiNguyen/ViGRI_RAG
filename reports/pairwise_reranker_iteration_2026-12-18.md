# Pairwise reranker experiment — ViGRI_RAG — 2026-12-18

## Purpose

Test whether adding each GRI card (title, description, reporting requirements, inclusion/exclusion cues, and taxonomy contrast notes) to a target paragraph helps rank disclosure codes better than the current Logistic Regression baseline. This is an experimental sparse pair scorer built with the repository's existing scikit-learn dependency; it is not a pretrained transformer cross-encoder.

## Leakage controls and scope

- Fit on expert-labeled train + calibration only; the frozen validation companies were used for diagnostics. Test rows were not loaded.
- Taxonomy cards and contrasts were read from the versioned project library. The reranker did not create or promote labels.
- Candidate generation used the existing top-5 retriever plus baseline fusion, then the current cap of 8.
- The reranker threshold was selected on validation micro-F1. Its resulting validation metrics are therefore selection diagnostics, not an unbiased performance estimate.
- Full pair examples, scores, per-code metrics, corpus hash, and candidate policy are in `pairwise_reranker_validation_2026-12-18.json`.

## Result

| Validation proposal policy | Micro precision | Micro recall | Micro-F1 | Supported macro-F1 | Disclosure exact match |
|---|---:|---:|---:|---:|---:|
| Existing Logistic Regression | 58.3% | 48.9% | 53.2% | 22.2% | 48.0% |
| Pairwise text-code reranker | 4.2% | 42.7% | 7.7% | 3.1% | 21.7% |

Candidate recall was 96.2% on this validation cohort. The reranker selected many wrong codes despite the gold code often being available in the candidate set. This confirms the recurring distinction: retrieval coverage does not make the final code decision accurate.

## Decision

Do not connect this pair scorer to the production labeling path. The experiment rejects this particular sparse pairwise formulation; it does not prove that every cross-encoder or LLM verifier would fail. A pretrained multilingual cross-encoder would require an approved model/dependency lifecycle and a company-grouped evaluation. Any future version must keep candidate generation fixed, tune thresholds on a separate development protocol, report per-code precision/recall and exact match, and pass a predeclared non-regression gate before integration.

The fixed corpus remains the limiting factor for codes with very few or no positive examples. This experiment cannot create evidence for such codes; those decisions should remain abstentions or review cases.

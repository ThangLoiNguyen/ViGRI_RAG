# KG-HTC research application to ViGRI_RAG

Date: 2026-12-16

## Changes applied

- Candidate paths now show the parent GRI topic when it is available, for example `ENV → GRI 302 (Energy) → GRI 302-1`.
- Each candidate now includes up to two official reporting requirements, in addition to its definition, inclusion cues, exclusions, and existing sibling-code distinctions.
- Added regression assertions for the parent topic and reporting requirements in the candidate prompt.

The change enriches label prototypes without adding unreviewed taxonomy facts or changing the model, training data, retrieval ranking, thresholds, or final label rules.

## Decisions based on existing evidence

- Retained flat top-5 retrieval plus baseline fusion and cap 8. The locked validation grid selected this policy over hierarchical retrieval under the project's objective of candidate label recall, all-label recall, and fewer candidates. Do not use the test split to retune it.
- Did not enable table row splitting in production. The existing three-workbook diagnostic found that flattening tables into row text reduced disclosure F1 from 64.2% to 62.9%; these reports overlap companies in training and the experiment did not evaluate row-level LLM reasoning.
- Did not add a graph database or auto-generate official GRI definitions. The current hierarchy is small and can be serialized directly; unsupported generated definitions risk corrupting authoritative distinctions.

## Validation pilot after prompt change

Command:

```powershell
.venv\Scripts\python.exe -m vigri.evaluate_llm --model gemma4:e2b --split validation --strategy standard --per-standard 1 --n-env 2 --n-negative 2 --out reports/prompt_prototype_validation_pilot_2026-12-16.json
```

This deterministic stratified pilot selected 9 validation blocks; 6 passed the environment filter and reached the LLM. All 6 returned structured output successfully. Results:

| Metric | Result |
|---|---:|
| ENV precision / recall / F1 | 100.0% / 71.4% / 83.3% |
| Disclosure micro precision / recall / F1 | 100.0% / 45.5% / 62.5% |
| Disclosure exact match | 1/5 (20.0%) |
| Candidate contains all gold codes | 4/5 (80.0%) |
| Review rate | 55.6% |
| Mean latency per LLM call | 79.55 seconds |

The pilot surfaced one candidate miss (`GRI 301-1`) and several missed disclosures despite valid structured output. It is too small to establish an improvement and has no paired run with the old prompt. Do not treat these figures as a benchmark or a production accuracy estimate.

## Verification

- `python -m pytest -q`: 56 passed.
- `python -m py_compile vigri/label_excel.py`: passed.
- Validation pilot ran only on the validation split. The test split and frozen runtime retrieval policy were not changed.

## Research references

- KG-HTC (ECAI 2025): https://journals.sagepub.com/doi/10.3233/FAIA251303
- HierPrompt (Findings of EMNLP 2025): https://aclanthology.org/2025.findings-emnlp.207/
- Dense retrieval and LLM hierarchical multi-label classification (COLING Industry 2025): https://aclanthology.org/2025.coling-industry.14.pdf
- TELEClass: https://arxiv.org/abs/2403.00165

# Split and evaluation integrity audit — 2026-12-18

## Scope

Corpus and expert labels were not changed. The official split manifest was not regenerated because its validation and test cohorts are already part of the historical benchmark and model-selection record. The test split was not loaded for this audit or for the attempted GroupKFold run.

## Findings from the active split manifest

- The release has 24 company groups: 14 train, 4 validation, 2 calibration, and 4 test. Company groups do not cross splits.
- Train has 84,815 blocks and 1,188 labeled disclosure blocks; validation has 17,929 blocks and 277 labeled disclosure blocks; calibration has 15,843 blocks and 110 labeled disclosure blocks; test has 21,442 blocks and 434 labeled disclosure blocks.
- The active manifest has 28 observed codes. Four taxonomy codes have no positive examples in the fixed corpus; six codes lack validation and test support. A split cannot create positives for those codes.
- Rare-code support remains fragile even where present. Calibration has only 2 companies and 110 disclosure blocks, with 15 observed codes. Per-code calibration estimates from this split are therefore unstable or unavailable for many labels.
- A 50-trial alternative search using the existing company anchors and split objective reproduced the exact active assignment and score (1.166). This supports keeping the manifest; it does not prove the objective is globally optimal or that another split would improve model generalization.

## Code correction

`vigri.cross_validate` previously loaded the complete sample corpus for GroupKFold, including the validation and test records. The CLI now builds CV folds from train plus calibration only. It uses the already locked thresholds from the separate validation report, and does not load validation or test rows into any fold. Its output now records this split boundary explicitly.

The original `reports/group_cv_report.json` was not overwritten. A fresh development-only run was attempted at `reports/group_cv_development_only_2026-12-18.json`; the three-fold run exceeded the available interactive execution window and was interrupted before producing a report. It is an incomplete run and provides no performance estimate. `vigri/cross_validate.py` passed `py_compile` after the edit.

## Interpretation and next decision

Rebalancing companies across splits may improve which labels can be measured, but cannot increase the training support for rare labels without taking examples away from another split. Here, fixed test/validation company anchors constrain reassignment, and a short search found no better assignment under the current objective. Do not replace the official split based on this experiment.

The immediate evaluation gap is variance across unseen companies, not a simple lack of row-level balance. Run the corrected CV on a machine/time budget that can finish it, preserve per-fold label support and metric ranges, and compare candidates only there. To prevent repeated test-driven choices, designate a new final holdout only after the development protocol is frozen; until then, treat the current test results as historically exposed.

This dataset does not support a defensible claim of fully automatic, high-precision labeling for every taxonomy code without review: missing-positive codes cannot be learned from the corpus, candidate recall is not final decision accuracy, and the previously measured forced-accept cohort had low precision and exact match. Keep the evidence/review safeguards until representative, company-held-out validation demonstrates the required operating quality.

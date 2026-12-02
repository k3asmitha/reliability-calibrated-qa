# Person C — Approved FinQA Calibration Decision and Freeze Record

## Approval

Person A approved the following decisions before any FinQA test evaluation:

- Final calibrator: seven-feature logistic regression, excluding `nli_entailment`.
- Baseline: calibrated raw-confidence-only logistic regression.
- Diagnostic: eight-feature model including `nli_entailment`.
- Primary selective-risk constraint: observed dev selective risk at most 20%.
- Stricter reference: 10% selective risk, reported even when no non-empty accepted set satisfies it.
- Freeze is authorized after train fitting and dev threshold selection. Person A will wait for the frozen configuration before running FinQA test.

## Final feature order

1. `raw_confidence`
2. `retrieval_score`
3. `retrieval_margin`
4. `entity_match`
5. `unit_match`
6. `temporal_match`
7. `decision_match`

`nli_entailment` is excluded. The diagnostic NLI model is retained only for comparison.

## Data populations

| Split | Complete rows | Original denominator | Incomplete / abstained |
|---|---:|---:|---:|
| FinQA train | 348 | 400 | 52 |
| FinQA dev | 355 | 400 | 45 |

Train and dev record IDs are disjoint. The CSVs contain no missing values among the retained rows. Incomplete rows are not used to fit the estimator or compute correctness-conditioned calibration metrics; they remain in the deployment denominator for coverage and are counted as abstentions.

## Dev comparison

| Model | Brier ↓ | NLL ↓ | ECE ↓ | Deployment AURC ↓ |
|---|---:|---:|---:|---:|
| Uncalibrated raw confidence | 0.3444 | 1.4648 | 0.4167 | 0.4354 |
| Calibrated raw-only | 0.1694 | 0.4933 | **0.0502** | 0.4354 |
| Calibrated seven-feature, no NLI | **0.1630** | **0.4873** | 0.0773 | 0.4027 |
| Diagnostic eight-feature, with NLI | 0.1627 | 0.4879 | 0.0641 | **0.4008** |

The seven-feature model improves Brier, NLL, and deployment AURC over the calibrated raw-only baseline, while raw-only has better ECE. This trade-off must be reported; the seven-feature model is selected by the approved feature policy and the broader metric comparison, not because it wins every metric. The eight-feature model is diagnostic only because NLI is excluded under the project policy.

## Approved dev operating point for the seven-feature model

- Primary constraint: selective risk ≤20%.
- Selected threshold: `0.6247142309429168`.
- Accepted: 36 of 400.
- Errors among accepted: 7.
- Observed selective risk: `7/36 = 19.44%`.
- Deployment coverage: `36/400 = 9.00%`.
- Abstentions: 364 of 400 (includes all 45 incomplete dev rows).
- 10% reference: no non-empty accepted set satisfies the constraint; report zero coverage and no threshold.

These are observed development-set results, not a guarantee of test-set performance.

## Fit and freeze procedure

- Fit `StandardScaler` and `LogisticRegression` on the 348 complete train rows only.
- Logistic regression configuration: `random_state=42`, `max_iter=3000`.
- Use the 355 complete dev rows only to select the threshold.
- Maximize the number accepted subject to empirical dev selective risk ≤20%.
- Preserve all 400 dev examples in the coverage denominator; incomplete rows are abstentions.
- Serialize the frozen estimator and write a metadata JSON containing feature order, coefficients, scaler parameters, threshold, operating point, input hashes, and software versions.
- Do not read FinQA test data during fitting or threshold selection. Person A runs the test evaluation once after receiving the frozen artifact.

## Freeze status

This document records the approved decision and expected operating point. The actual serialized freeze is complete only after `experiments/calibration/freeze_finqa_calibrator.py` successfully creates both:

- `data/runs/frozen_finqa_calibrator.joblib`
- `data/runs/frozen_finqa_calibration.json`

The metadata JSON is the authoritative record of the actual fitted coefficients, scaler statistics, input hashes, selected threshold, and software versions. Do not describe the estimator as frozen until those artifacts exist and have been checked.

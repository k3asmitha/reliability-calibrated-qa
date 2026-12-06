# Person C — Calibration Protocol and Evaluation Rules

## 1. Objective and current project scope

Confidence calibration aims to make predicted confidence correspond to observed correctness frequency. Calibration does not improve answer generation; it improves the interpretation of model confidence and supports selective answering.

**Current scope is development-stage only.** The FinQA and EI test splits must remain untouched. This current scope supersedes the later test-evaluation activities described in the original Locked v2 schedule; do not run or plan test evaluation as part of this handoff.

## 2. Approved FinQA calibrator

The approved final feature set is a seven-feature logistic regression model, in this exact order:

- `raw_confidence`
- `retrieval_score`
- `retrieval_margin`
- `entity_match`
- `unit_match`
- `temporal_match`
- `decision_match`

`nli_entailment` is excluded under the project's NLI feature policy. The calibrated raw-only model is the baseline; the eight-feature model including NLI is diagnostic only.

Implementation: `calibration/feature_calibrator.py`.

Preprocessing and estimator: `StandardScaler` followed by `LogisticRegression(random_state=42, max_iter=3000)`. Both scaler and classifier are fitted on train data only.

## 3. Data and incomplete records

| Split | Complete | Original total | Incomplete |
|---|---:|---:|---:|
| Train | 348 | 400 | 52 |
| Dev | 355 | 400 | 45 |

Only complete rows with valid features and `is_correct` are used for fitting or correctness-conditioned metrics. Incomplete rows are not assigned an artificial confidence or correctness label. For deployment coverage and abstention, the original denominator of 400 is retained, and every incomplete row counts as an abstention.

Train and dev IDs must be disjoint. The freeze script validates row counts, required columns, finite feature values, binary labels, unique IDs, and split disjointness.

## 4. Fit, threshold selection, and freeze

1. Fit scaler and logistic regression on the 348 complete train rows.
2. Predict confidence on the 355 complete dev rows.
3. Select the threshold on dev to maximize accepted examples subject to the approved primary observed selective-risk constraint of ≤20%.
4. Retain the 10% result as a stricter reference, including an infeasible/no-accepted result if appropriate.
5. Freeze the fitted estimator and threshold; record input hashes, feature order, scaler parameters, coefficients, software versions, and dev operating point.
6. Keep the FinQA test split untouched under the current development-only project scope. The frozen artifact is retained for development-stage transfer checks only.

The historical freeze command was:

```powershell
python experiments\calibration\freeze_finqa_calibrator.py
```

The freeze has already been completed and verified. Do not rerun this command, refit the estimator, or reselect the threshold.

It writes `data/runs/frozen_finqa_calibrator.joblib` and `data/runs/frozen_finqa_calibration.json`.

## 5. Approved dev operating point

For the seven-feature model, the approved threshold is `0.6247142309429168`. On dev, it accepts 36/400 examples (9.00% coverage), with 7 errors among 36 accepted answers (19.44% observed selective risk). The 45 incomplete dev examples count as abstentions. This is an observed development result, not a guarantee of performance on another dataset or split.

At the stricter 10% target, no non-empty accepted set satisfies the constraint for this model. Report zero coverage and no selected threshold; do not imply that the 10% target was achieved.

## 6. Metric comparison and trade-off

The seven-feature model improves dev Brier (0.1630 vs 0.1694), NLL (0.4873 vs 0.4933), and deployment AURC (0.4027 vs 0.4354) relative to calibrated raw-only. Raw-only has better ECE (0.0502 vs 0.0773). Report this trade-off explicitly; do not claim the seven-feature model wins every metric.

The eight-feature NLI model is diagnostic only. The uncalibrated raw-confidence model and calibrated raw-only model remain comparison baselines.

## 7. Metrics

Report Brier score, NLL, ECE (10 bins), full deployment risk-coverage curve, deployment AURC, bootstrap 95% confidence intervals (at least 1,000 resamples), and operating-point risk, coverage, accepted count, and abstentions. Calibration metrics on complete rows and deployment coverage over the full denominator must be clearly distinguished.

## 8. Post-freeze and cross-domain development evaluation

Do not refit the FinQA calibrator or reselect its threshold. EI development outputs may be evaluated through the frozen FinQA calibrator and threshold for zero-shot transfer, using only the approved development splits. Do not access either domain's test split under the current project scope.

## 9. Freeze status

The estimator is operationally frozen. The checked artifact is `data/runs/frozen_finqa_calibrator.joblib`; its SHA256 is `c6102546f915a033e0841e11913e0926d459691c5e14d55196e62681accfee33`. The matching metadata file is `data/runs/frozen_finqa_calibration.json`, whose status is `FROZEN` and whose threshold is `0.6247142309429168`. The artifact hash matches the metadata. Do not rerun the freeze procedure or alter the model or threshold. Both test splits remain untouched and out of scope.

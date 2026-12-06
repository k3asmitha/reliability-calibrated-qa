# Person C — Calibration Implementation Addendum (Superseded Decision Updated)

This addendum documents the implementation details. For the approved feature set, selective-risk objective, dev results, and freeze status, see `person_c_calibration_decision.md` and `person_c_calibration_protocol.md`.

## Feature configurations

1. `uncalibrated_raw_confidence`: raw confidence without logistic calibration.
2. `calibrated_raw_only`: logistic regression using `raw_confidence` only.
3. `calibrated_7_features_no_nli`: approved seven-feature logistic regression.
4. `diagnostic_8_features_with_nli`: diagnostic-only model including `nli_entailment`.

The final feature set excludes NLI under the locked project policy. The approved primary dev operating constraint is selective risk ≤20%; 10% remains a stricter reference. This supersedes the earlier proposal in this addendum that treated 10% as the primary objective and 20% as merely exploratory.

## Preprocessing and fitting

`FeatureCalibrator` uses `StandardScaler` followed by `LogisticRegression`. The scaler and classifier are fitted on the 348 complete train records only. The 355 complete dev records are used for metrics and threshold selection. Feature order is explicit; missing and non-finite values are rejected.

## Threshold and incomplete records

The selected threshold maximizes the number of accepted dev examples subject to observed selective risk ≤20%. For the approved seven-feature model, the recorded operating point is threshold `0.6247142309429168`, 36 accepted of 400 (9% coverage), and 7/36 observed selective risk (19.44%). This is a dev observation, not a guarantee of performance on another dataset or split.

The 45 incomplete dev records count as abstentions in the full denominator of 400. The 52 incomplete train records are excluded from fitting but retained in train completeness reporting. Missing values are not converted to zero.

## Freeze status and reproducibility

The freeze procedure has already been run and its outputs are present and verified. Do **not** rerun `experiments\calibration\freeze_finqa_calibrator.py`, refit the model, or reselect the threshold. The checked joblib hash and metadata threshold are recorded in `person_c_calibration_protocol.md` and `person_c_calibration_decision.md`. The freeze procedure does not read test data or call external APIs. Current project scope prohibits test-split access.

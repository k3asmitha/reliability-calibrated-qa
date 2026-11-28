# Person C — Calibration Protocol and Evaluation Rules

## 1. Objective

Confidence calibration aims to make predicted confidence correspond to observed correctness frequency.

For example, among answers assigned confidence 0.80, approximately 80% should be correct over a sufficiently large representative set.

Calibration does not improve the answer-generation model itself. It improves the interpretation of confidence.

## 2. Current calibrator

Implementation:

`calibration/calibrator.py`

Model: Logistic Regression

Current input feature:

- `raw_confidence`

Target:

- `is_correct` (binary: 0 or 1)

The current implementation uses one feature only. Retrieval scores, NLI scores, verification flags, and other features are not currently included in the calibrator.

## 3. Input requirements

Each calibration example must contain:

| Field | Description |
|---|---|
| `raw_confidence` | Original model confidence in range [0,1] |
| `is_correct` | Ground-truth correctness label, 0 or 1 |

Inputs must be:

- Non-empty
- Finite
- Correctly aligned
- Confidence values within [0,1]
- Binary correctness labels
- Contain both classes during model fitting

Invalid input is rejected.

## 4. Dataset split protocol

Use separate splits for the following purposes:

### Training split

Used to fit the calibration model.

### Development split

Used for model selection and selecting an abstention threshold, if applicable.

### Test split

Used only for final evaluation.

The test set must not be used to fit the calibrator, select the threshold, or modify system parameters.

## 5. Fitting and freezing

1. Collect eligible training records.
2. Fit the calibrator on training data only.
3. Evaluate candidate decisions and thresholds on development data.
4. Select the threshold according to the predefined objective.
5. Freeze the calibrator and selected threshold.
6. Evaluate once on the held-out test split.

After freezing, additional fitting must be rejected.

Implementation supports a `freeze()` operation and prevents fitting after freezing.

## 6. Incomplete records

Records marked incomplete must not be silently discarded.

Report:

- Total records processed
- Complete records
- Incomplete records
- Incomplete rate
- Breakdown of incomplete reasons

Incomplete records must be excluded from calibration fitting when required calibration inputs or correctness labels are unavailable or invalid.

For final evaluation, report completeness separately from accuracy and calibration metrics.

Do not treat missing confidence as zero confidence.

Do not treat missing NLI as an NLI score of zero.

## 7. Metrics

### Brier Score

Measures squared error between predicted confidence and observed correctness.

Lower is better.

### Negative Log-Likelihood (NLL)

Penalizes confident incorrect predictions strongly.

Lower is better.

### Expected Calibration Error (ECE)

Measures the weighted discrepancy between average confidence and observed accuracy across confidence bins.

Lower is better.

### AURC

Area under the risk-coverage curve. Evaluates selective prediction as low-confidence predictions are rejected.

Lower is better.

### Bootstrap confidence intervals

Use bootstrap resampling to quantify uncertainty in metric estimates.

Report the point estimate and 95% confidence interval.

## 8. Domain comparison

When comparing FinQA and Evidence Inference:

- Compute the metrics independently for each domain.
- Report the difference between domains.
- Use uncertainty estimates when comparing results.
- Avoid concluding that one domain is better based only on a small numerical difference.

## 9. Current limitations

- Current calibrator uses raw confidence as its sole feature.
- Calibration performance on a sufficiently large real pipeline dataset has not yet been established.
- The calibration protocol requires eligible records with valid confidence and correctness labels.
- Threshold selection objective still needs to be agreed upon and explicitly fixed before final evaluation.
- The current API smoke test is diagnostic only and must not be treated as a final calibration dataset.

## 10. Status

Calibration implementation: Completed.

Metric utilities: Implemented and unit-tested.

Calibrator validation and freezing: Implemented and unit-tested.

Real-data calibration evaluation: Pending eligible dataset.

Final threshold selection: Pending agreed objective and development data.

Final test evaluation: Pending frozen pipeline and held-out data.

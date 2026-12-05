# Evidence Inference: Feature Contract

## Purpose

This document defines how the seven frozen FinQA calibration features will be computed for Evidence Inference (EI). The EI pipeline must preserve the feature names, order, and binary verification semantics expected by the frozen FinQA calibrator.

## Required feature order

1. `raw_confidence`
2. `retrieval_score`
3. `retrieval_margin`
4. `entity_match`
5. `unit_match`
6. `temporal_match`
7. `decision_match`

## Feature definitions

| Feature | EI operational definition |
|---|---|
| `raw_confidence` | Model confidence in its predicted classification |
| `retrieval_score` | Retrieval score of the selected evidence |
| `retrieval_margin` | Difference between the top two evidence retrieval scores |
| `entity_match` | Whether cited evidence refers to the requested intervention, comparator, and outcome |
| `unit_match` | 1 if not applicable or supported; 0 if required but missing or unsupported |
| `temporal_match` | 1 if not applicable or supported; 0 if required but missing or unsupported |
| `decision_match` | Whether the predicted classification is internally consistent with the decision procedure and supported by cited evidence |

## Verification encoding

- Verification features use binary values: 0 or 1.
- For unit and temporal checks, not applicable is encoded as 1.
- If a check is applicable but required information is missing or unsupported, encode 0.
- If extraction fails and applicability cannot be determined, mark the record incomplete.
- Do not assign arbitrary defaults to incomplete records.

## Gold-label separation

Gold labels must never be used to compute any calibration feature.

The gold label is used only to calculate `is_correct` during evaluation.

In particular, `decision_match` must not compare the predicted classification against the gold label.

## Frozen calibrator compatibility

The EI pipeline must use the exact seven-feature order listed above.

Do not add `nli_entailment` or any other feature to the frozen calibrator input.

The frozen FinQA calibrator and threshold remain unchanged for zero-shot EI evaluation.

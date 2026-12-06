# Person C — EI NLI Integration and Frozen Transfer Evaluation

## Scope (development stage only)

The project stops at development-stage evaluation. The EI test split must remain untouched. This module integrates Person B's EI records with the frozen FinQA calibrator; it does not implement EI classification or fit/modify any calibrator.

## 1. Seven-feature contract

The EI feature vector must contain exactly these seven features, in this order:

1. `raw_confidence`
2. `retrieval_score`
3. `retrieval_margin`
4. `entity_match`
5. `unit_match`
6. `temporal_match`
7. `decision_match`

The model input is constructed only from `record["features"]` using this fixed order. `gold_answer` is never a feature. `is_correct` is used only as the evaluation target/label and never enters the model input. Missing or non-finite features are not imputed: the record must be marked incomplete by Person B and excluded from complete records. If a record marked complete has a missing, extra, non-finite, or invalid feature, the evaluator fails closed.

## 2. NLI staging

During Person B's 400-example run, `verification.nli_entailment` remains `null` as an intermediate placeholder. Person B does not need to run NLI or make additional Cohere calls for it. After the run, Person C runs `nli/ei_enrichment.py` over complete records and matching sidecars. The enrichment computes NLI from cited passages only, writes a numeric score to `verification.nli_entailment`, and leaves the seven-feature mapping and order unchanged. NLI is diagnostic metadata only; it is not included in the feature vector.

The raw pre-enrichment records are intentionally not schema-v2-valid because schema v2 requires numeric `verification.nli_entailment`. Run schema validation only on the NLI-enriched records.

Example:

```powershell
python -m nli.ei_enrichment `
  --records data\runs\person_b_ei\train.records.jsonl `
  --sidecars data\runs\person_b_ei\train.sidecar.jsonl `
  --output data\runs\person_b_ei\train.records.nli.jsonl

python schema\validate.py data\runs\person_b_ei\train.records.nli.jsonl
```

## 3. Frozen FinQA transfer evaluation

The evaluator loads the frozen FinQA artifact and metadata, checks the SHA256, exact feature order, recorded scikit-learn version, and approved threshold, then predicts EI correctness probabilities. It does not fit or modify a model. The approved threshold is `0.6247142309429168`. The artifact hash is `c6102546f915a033e0841e11913e0926d459691c5e14d55196e62681accfee33`.

Run the development-stage transfer check only after enrichment and schema validation:

```powershell
python -m experiments.calibration.evaluate_ei_transfer `
  --records data\runs\person_b_ei\train.records.nli.jsonl `
  --sidecars data\runs\person_b_ei\train.sidecar.jsonl `
  --split train --smoke-only --bootstrap 1000 `
  --output data\runs\person_c_ei_train_transfer_report.json
```

The CLI supports `pilot`, `train`, and `validation` only. Test evaluation is disabled by the current project scope.

## 4. Metrics and incomplete records

- Brier score, NLL, and 10-bin ECE use complete records only.
- Raw-confidence baseline and frozen-calibrator metrics use the same complete records.
- Deployment coverage, abstention, risk-coverage, and AURC use the full sidecar denominator.
- Incomplete/error attempts are excluded from the feature matrix and correctness-conditioned metrics and count as abstentions for deployment metrics.
- A missing feature in a supposedly complete record is a hard error, not a reason to impute.
- Bootstrap confidence intervals use at least 1,000 resamples.

The raw and calibrated predictions are probabilities in `[0, 1]`; the evaluator reports them and does not change the frozen threshold.

## 5. Frozen artifact/environment constraints

- Feature order is immutable.
- The FinQA model and threshold are immutable.
- NLI remains metadata only.
- The runtime scikit-learn version must match the version recorded in `data/runs/frozen_finqa_calibration.json` (currently `1.9.1`) before loading the joblib artifact.
- No EI recalibration, no test-set access, and no extra Cohere calls for evaluation.

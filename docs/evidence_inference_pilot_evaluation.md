# Person B — Evidence Inference Pilot Evaluation and Handoff

## 1. Pilot execution

The 10-example Evidence Inference pilot has been completed.

- Unique prompts: 10
- Sidecar attempts: 13 (including retries)
- Complete predictions: 9
- Incomplete predictions: 1
- Gold evaluation: original training annotations
- Test split: untouched
- Additional Cohere calls required for evaluation: none

## 2. Evaluation results

Accuracy on complete predictions:

**7/9 = 77.8%**

Per-class results:

| Gold class | Correct | Accuracy |
|---|---:|---:|
| No significant difference | 5/6 | 83.3% |
| Significantly decreased | 1/1 | 100% |
| Significantly increased | 1/2 | 50.0% |

The incomplete prompt was 1009 and was excluded from accuracy. Its incomplete reasons were:
- insufficient_evidence
- missing_or_invalid_feature:decision_match
- prediction_not_complete

## 3. Error analysis

**Prompt 10092**

Gold: significantly increased  
Prediction: significantly decreased

The model correctly recognized that the negative change in Sheehan Disability Scale score represented improvement, but mapped the improvement to the wrong direction label.

This suggests a need to distinguish the direction of the numerical measurement from the direction of clinical benefit.

**Prompt 10141**

Gold: no significant difference  
Prediction: significantly decreased

The model cited a statistically significant postoperative 24-hour TOS difference. The annotation appears to use a different comparison or timepoint.

This should be reviewed as a possible evidence-selection/timepoint ambiguity rather than automatically treated as a simple classification error.

## 4. Confidence and token alignment

For the nine complete predictions:

- Minimum raw confidence: 0.999998609228
- Median raw confidence: 0.999999463559
- Mean raw confidence: 0.999999421615
- Maximum raw confidence: 0.999999940395
- Known answer-token alignment results: 9
- Alignment failures: 0

These values are uncalibrated model-derived confidence estimates. Their extremely high values, including on incorrect predictions, demonstrate that raw confidence should not be interpreted as empirical correctness probability.

Calibration remains necessary.

## 5. Verification and feature contract

Person B's frozen seven-feature order remains:

1. raw_confidence
2. retrieval_score
3. retrieval_margin
4. entity_match
5. unit_match
6. temporal_match
7. decision_match

NLI entailment remains metadata only and must not be added to the seven-feature calibrator input.

The updated verification implementation and regression tests were committed and pushed:

Commit: `d60f5c9`  
Message: Improve EI evidence verification and regression tests

The current verification implementation includes the `nli_entailment: None` metadata placeholder. Historical pilot records were generated before that update and do not contain this placeholder; they should not be mistaken for evidence that NLI has been computed.

## 6. Testing

The relevant test suites passed:

- Person B verification tests: 28 passed
- Person B tests: 52 passed
- Shared tests: 197 passed (historical run at the time of this report)
- Later local verification of the updated Person C handoff archive: 205 passed in 23.74s on 6 December 2026

No test split evaluation has been performed.

## 6A. Artifact reconciliation warning

The report totals above are not reproducible from the JSONL snapshot currently included in this archive. The included `data/runs/person_b_ei_live_pilot/train_10.sidecar.jsonl` contains 7 rows, and `train_10.records.jsonl` plus `train_10.nli_enriched.records.jsonl` each contain 6 records. The records contain prompt IDs `10092`, `10135`, `10141`, `10160`, `10166`, and `10170`; the sidecar additionally contains `1009`.

Until Person B supplies the matching 13-attempt/9-complete final artifacts or confirms that these files are an obsolete partial snapshot, the reported 10-prompt pilot is not independently reproducible from this archive. Do not use the report alone as the approval basis for the 400-example run.

## 7. Recommendations and outstanding work

1. Review the two incorrect examples, particularly direction-of-benefit handling and timepoint ambiguity.
2. Person C should proceed with shared NLI integration, keeping NLI outside Person B's frozen seven-feature input.
3. Decide how historical pilot records should be represented in the shared NLI metadata schema.
4. Review the pilot results and confidence behavior before authorizing the full 400-example run.
5. Keep the test split untouched until the Week 6 evaluation after calibrator freeze.

**Conclusion:** The 10-example pilot is complete as an execution and diagnostic exercise. It demonstrates functioning retrieval, classification, answer-token alignment, and verification, while exposing directionality and evidence-selection errors. Its accuracy and raw confidence are preliminary diagnostics, not evidence of calibrated reliability.
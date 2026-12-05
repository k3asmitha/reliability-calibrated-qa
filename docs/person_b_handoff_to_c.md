# Person B → Person C Handoff
## Evidence Inference (EI) Component — 5 December 2026

### 1. Handoff status

**Status: Ready for integration; final EI evaluation pending.**

Person B has implemented a functioning Evidence Inference pipeline, including dataset loading, BM25 retrieval, evidence packet construction, LLM-based classification, confidence extraction, domain-specific verification, and schema-compatible output records.

The component has been tested locally and has successfully completed real Cohere model calls.

The implementation is ready for Person C to begin integration. However, the EI verification heuristics and 10-example live pilot still need additional review before larger-scale evaluation.

### 2. Implemented components

| Component | Implementation | Status |
|---|---|---|
| Dataset loader | Official EI train/validation/test splits | Implemented |
| Split verification | Article-level split overlap checks | Passed |
| Retrieval | BM25 with configurable top-k | Implemented |
| Evidence processing | Evidence packets with passage IDs, text, scores and offsets | Implemented |
| Classification | Cohere Command A+ | Working |
| Confidence extraction | Answer-token logprob aggregation | Working |
| Entity verification | Rule-based ICO matching | Needs refinement |
| Unit verification | Rule-based unit checks | Implemented |
| Temporal verification | Rule-based temporal checks | Implemented |
| Decision verification | Rule-based classification/evidence consistency | Needs refinement |
| Pipeline | Complete records and incomplete-attempt sidecars | Implemented |

### 3. Important files

Person B implementation:

- `person_b_ei/src/dataset_loader.py`
- `person_b_ei/src/retrieval.py`
- `person_b_ei/src/evidence_processing.py`
- `person_b_ei/src/verification.py`
- `person_b_ei/pipeline.py`
- `person_b_ei/evaluate_retrieval.py`
- `person_b_ei/run_mock_pipeline.py`
- `llm/ei_classification.py`

Feature contract:

- `docs/person_b_ei_feature_contract.md`

Tests:

- `person_b_ei/tests/`

### 4. Dataset and retrieval results

The official dataset splits were checked for article-level leakage:

| Split | Unique article IDs |
|---|---:|
| Train | 3,562 |
| Validation | 443 |
| Test | 449 |

There was zero pairwise overlap between these splits.

The training loader currently supports a maximum of 400 examples by default.

Initial validation retrieval evaluation:

| Metric | Result |
|---|---:|
| Recall@1 | 0.3048 |
| Recall@5 | 0.6824 |
| Recall@10 | 0.8747 |
| Hit@5 | 0.7349 |
| Hit@10 | 0.9014 |
| MRR@5 | 0.4978 |
| MRR@10 | 0.5213 |

These results use a 50% gold-span coverage matching heuristic. There were 1,207 prompts with usable evidence and 51 prompts without usable evidence. A total of 97 invalid annotation offsets were identified.

The retrieval results are an initial benchmark, not a final evaluation.

### 5. EI feature contract

Person B implements the following seven-feature order:

1. `raw_confidence`
2. `retrieval_score`
3. `retrieval_margin`
4. `entity_match`
5. `unit_match`
6. `temporal_match`
7. `decision_match`

The feature vector follows `docs/person_b_ei_feature_contract.md`.

Important:

- Gold labels must never be used as input features.
- `gold_answer` and `is_correct` are evaluation-only fields.
- N/A unit and temporal checks are represented as 1 under the current contract.
- Unknown or unavailable verification values must not be silently replaced with arbitrary defaults.
- Incomplete examples must not enter the complete-record dataset.
- The EI contract specifies seven features and does not include `nli_entailment`.

Person C should preserve this feature order when integrating the EI records.

### 6. Real Cohere pilot

A real-model pilot of 10 examples was started using Cohere Command A+.

The first reviewed examples demonstrate that:

- Cohere API calls work.
- JSON extraction works.
- Logprob alignment works.
- Valid EI labels are being generated.
- Evidence citations are being returned.
- Raw confidence is being extracted.

Examples reviewed so far:

| Prompt ID | Prediction | Pipeline status | Gold comparison |
|---|---|---|---|
| 1009 | Insufficient evidence | Incomplete | Not included as a complete record |
| 10092 | Significantly decreased | Complete | Incorrect |
| 10135 | No significant difference | Complete | Correct |

The first example was correctly retained as incomplete because `insufficient evidence` is not one of the three permitted classification labels.

Raw confidence values are currently very high, approximately 0.999999 in these examples. These are uncalibrated model confidence values and must not be interpreted as calibrated probabilities.

The remaining pilot examples still need review.

### 7. Automated testing

Latest test results:

```text
python -m pytest -q person_b_ei/tests/test_verification.py

13 passed

python -m pytest -q person_b_ei/tests/

37 passed

python -m pytest -q tests/

197 passed
```

The root test suite and Person B tests are passing.

Passing unit tests establish software behavior for the tested cases; they do not establish clinical or semantic correctness of the verification heuristics.

### 8. Known limitations

**A. Entity verification**

The current implementation relies on normalized exact substring matching of outcome, intervention and comparator names.

This is too strict for some equivalent descriptions and abbreviations. False mismatches are occurring even when cited evidence appears relevant.

**B. Decision verification**

The current implementation uses lexical patterns to identify significant increases, decreases and non-significant differences.

It can fail to recognize valid evidence when wording or statistical reporting differs from the expected patterns.

**C. Incomplete predictions**

Predictions such as `insufficient evidence` remain incomplete and are excluded from complete records. They should remain available in sidecars for diagnostic analysis.

**D. Confidence**

Raw logprob confidence is not calibrated. Person C's calibration work is essential.

**E. NLI**

NLI integration and feature selection remain under Person C's responsibility. The EI seven-feature contract does not currently include NLI.

### 9. Work remaining for Person B

The following work will continue:

1. Finish reviewing all 10 real EI pilot examples.
2. Refine entity verification.
3. Refine decision verification.
4. Add targeted tests for observed false mismatches.
5. Rerun the pilot using cached responses where available.
6. Document the final pilot accuracy and incomplete-example rate.
7. Prepare a clean EI records/sidecars handoff.

No 400-example live run should be started until the pilot and verification checks have been reviewed.

### 10. What Person C can do now

Person C does not need to wait for the remaining Person B work.

Person C can begin:

1. Inspecting the seven-feature EI output contract.
2. Integrating the Person B pipeline output.
3. Checking feature ordering and missing-value handling.
4. Confirming that incomplete records are excluded.
5. Continuing the FinQA calibration pipeline.
6. Preparing the frozen calibrator and threshold selection workflow.
7. Preparing the later zero-shot EI transfer evaluation.

The EI test set must remain untouched until the project reaches the planned final test evaluation stage.

### 11. Important project constraints

- CPU-only/free-tier compute.
- No unnecessary API calls.
- Cohere trial budget is limited; reuse cached responses where possible.
- Do not use test data for development or calibration.
- Train data is used for calibrator fitting and development data for threshold selection according to the locked project plan.
- Calibration and threshold selection must be frozen before the final test evaluation.
- EI results are a zero-shot transfer evaluation using the frozen FinQA calibrator, not a separately fitted EI calibrator.

### 12. Overall conclusion

Person B has delivered a functioning EI retrieval and classification pipeline with real Cohere integration, logprob confidence extraction, structured records, and automated tests.

The implementation is sufficiently developed for Person C to begin integration and continue the shared calibration work.

The remaining Person B tasks concern verification quality, pilot review and final EI evaluation readiness. These are active refinements, not blockers to Person C beginning their work.

**Handoff date:** 5 December 2026  
**Owner:** Person B — Evidence Inference  
**Next step:** Person C begins integration while Person B completes the remaining verification and pilot work.
# Person B → Person C Handoff
## Evidence Inference (EI) Component — 5 December 2026

### 1. Handoff status

**Status: Person C integration implemented; 400-example development run not yet authorized.**

Person B has implemented the Evidence Inference pipeline, including dataset loading, BM25 retrieval, evidence packet construction, LLM-based classification, confidence extraction, domain-specific verification, and complete-record/sidecar output.

The updated pilot report describes a completed 10-prompt pilot and a verification update (commit `d60f5c9`). However, the JSONL files included in this archive do not match the report totals. See `person_c_ei_400_run_gate.md`; the pilot artifact reconciliation and Cohere budget confirmation remain required before the 400-example run can start.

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

### 6. Real Cohere pilot — report versus included artifacts

The current `docs/evidence_inference_pilot_evaluation.md` reports a completed pilot with 10 unique prompts, 13 sidecar attempts (including retries), 9 complete predictions, and 1 incomplete prediction. It reports 7/9 accuracy on complete predictions and documents two classification errors.

**The included JSONL snapshot does not reproduce those totals:** `data/runs/person_b_ei_live_pilot/train_10.sidecar.jsonl` contains 7 rows, while `train_10.records.jsonl` and `train_10.nli_enriched.records.jsonl` each contain 6 records. The seven sidecar prompt IDs are `1009`, `10092`, `10135`, `10141`, `10160`, `10166`, and `10170`. The records contain the six IDs other than `1009`.

Therefore, treat the report's 10-prompt/13-attempt/9-complete figures as reported results, not independently reproducible from the files in this archive. Person B must supply the matching final artifacts or confirm that the included files are an obsolete partial snapshot. Do not silently treat these files as the complete pilot.

The report records raw confidence values near 0.999999, including on incorrect predictions. These are uncalibrated estimates and must not be interpreted as empirical correctness probabilities.

### 7. Automated testing

Latest test results:

```text
python -m pytest -q person_b_ei/tests/test_verification.py

13 passed

python -m pytest -q person_b_ei/tests/

37 passed

python -m pytest -q tests/

197 passed (historical result recorded at the time of this handoff)

Latest local verification of the updated Person C handoff archive: `python -m pytest tests -q` → 205 passed in 23.74s (6 December 2026). This is a separate, later run; do not overwrite the historical result above.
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

Before the 400-example run:

1. Reconcile the pilot report with the included records and sidecars by supplying the matching final pilot artifacts or confirming that the archive contains an obsolete partial snapshot.
2. Confirm that the current verification implementation and its known entity/decision limitations are accepted for this development run; retain those limitations in the analysis.
3. Confirm available Cohere budget and the exact run configuration.
4. Then obtain Person C's explicit go-ahead for a 400-example **EI training-split-only** run.

Until these conditions are met, do not start the 400-example live run.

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

The EI test split must remain untouched. The current project scope ends at development-stage evaluation; no test evaluation is authorized in this handoff.

### 11. Important project constraints

- CPU-only/free-tier compute.
- No unnecessary API calls.
- Cohere trial budget is limited; reuse cached responses where possible.
- Do not use test data for development or calibration.
- Train data is used for calibrator fitting and development data for threshold selection according to the locked project plan.
- The FinQA calibrator and threshold are already frozen; do not refit or change them. Test-split access is out of scope.
- EI results are a zero-shot transfer evaluation using the frozen FinQA calibrator, not a separately fitted EI calibrator.

### 12. Overall conclusion

Person B has delivered a functioning EI retrieval and classification pipeline with real Cohere integration, logprob confidence extraction, structured records, and automated tests.

The implementation is sufficiently developed for Person C to begin integration and continue the shared calibration work.

The remaining Person B tasks concern verification quality, pilot review and final EI evaluation readiness. These are active refinements, not blockers to Person C beginning their work.

**Handoff date:** 5 December 2026  
**Owner:** Person B — Evidence Inference  
**Next step:** Person C begins integration while Person B completes the remaining verification and pilot work.
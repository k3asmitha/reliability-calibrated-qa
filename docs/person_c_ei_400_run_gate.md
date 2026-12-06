# Person C → Person B: EI 400-example development-run gate

## Contract confirmation

| Person B question | Person C confirmation |
|---|---|
| Seven-feature contract compatible? | Yes. The frozen FinQA calibrator and EI contract use the exact seven-feature order documented in `person_b_ei_feature_contract.md`. |
| Are `gold_answer` and `is_correct` excluded from calibrator inputs? | Yes. The EI pipeline performs classification and verification before reading the gold label. The evaluator constructs `X` only from the seven named features; `is_correct` is used only as `y` for evaluation. |
| Do EI records match schema v2? | Final enriched records do. Raw Person B records contain `verification.nli_entailment: null`, which is not valid against the frozen schema's numeric NLI requirement. Enrich first, then run `schema/validate.py`. |
| Should NLI be populated during the 400 run? | No. Person B leaves the intermediate placeholder as `null`. Person C runs NLI enrichment after the 400 run; NLI is numeric metadata only and never enters the seven-feature vector. |
| Input/output and incomplete handling? | Input is a JSONL of complete records plus a sidecar JSONL containing every attempted prompt. Model input is an `n × 7` numeric matrix in the fixed order. `predict` returns one correctness probability per complete record in `[0,1]`. Incomplete records are omitted from `X` and correctness metrics, but count as abstentions in the full sidecar denominator. Missing/invalid features in a complete record cause a hard error; no imputation. |
| Is the current implementation and pilot approved? | The seven-feature interface and Person C integration tests pass. Full approval of the 10-example pilot is **pending artifact reconciliation**: the report documents 10 unique prompts, 9 complete and 1 incomplete, while the included `person_b_ei_live_pilot/train_10.*.jsonl` snapshot contains only 7 sidecar rows and 6 complete records. Person B must supply the matching final pilot records/sidecars or confirm that the included files are an obsolete partial run. The pilot report also identifies two classification errors and known lexical verification limitations; these should remain documented as limitations, not hidden. |

## 400-example run authorization

**Conditional approval only; do not start until all three conditions are met:**

1. Person B supplies the matching final pilot records/sidecars or confirms that the included pilot JSONL files are an obsolete partial snapshot.
2. Person B confirms that the updated verification implementation in the current shared repository is the intended version for the 400-example run and that its documented entity/decision limitations will be retained in the analysis.
3. Person B confirms available Cohere budget for the run.

After these conditions are resolved and Person C gives explicit go-ahead, Person B may run 400 examples from the EI training split only. Keep the test split untouched. Do not train an EI calibrator, alter the frozen FinQA model or threshold, or make additional Cohere calls for evaluation. Retain all 400 sidecars, including incomplete/error reasons, plus complete records, run config, sample IDs, and API usage.

After Person B finishes: Person C runs NLI enrichment, validates the enriched records against schema v2, and performs development-only zero-shot transfer evaluation with the frozen FinQA calibrator.

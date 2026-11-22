# Data contract: Person A (FinQA pipeline) -> Person C (NLI, calibration, metrics)

Written 2026-11-22. If code and this file disagree, the code (`person_a_finqa/pipeline.py`) wins; tell A.

## Files per run (`data/runs/<provider>_<split>_n<N>_seed<S>_k<K>.*`)
| file | contains |
|---|---|
| `.sidecar.jsonl` | ONE line per example attempt; the LATEST line per `id` wins. Every example appears, complete or not. |
| `.records.jsonl` | schema_v2 records for `status == "complete"` examples only. DERIVED from the sidecar (regenerate with `pipeline.export_records(prefix)`). This is what the calibrator may fit on. |

## Sidecar line fields
`id`, `status` (`complete` / `incomplete` / `error`), `incomplete_reasons` (list), `record` (the schema_v2 record),
`is_correct`, `raw_confidence`, `verification` (5 fields), `answer`, `program`, `fact_sources`, `nli_premise_ids`,
`alignment_reason`, `alignment_diagnostics`, `finish_reason`, `raw_text_len`, `raw_text_tail`, `from_cache`,
`match_how`, `human_answer_agrees`, `retrieval_any_gold_in_evidence`, `retrieval_all_gold_in_evidence`,
`verification_diagnostics`.

## Calibrator features and label
Features, all taken from `record` (8 total; booleans -> 0/1):
`retrieval_score`, `retrieval_margin`, `raw_confidence`, `verification.entity_match`, `verification.unit_match`,
`verification.temporal_match`, `verification.nli_entailment`, `verification.decision_match`.
Label: `record.is_correct`.
- `retrieval_score` is a raw, unbounded BM25 score: standardise it INSIDE the calibrator, fitting the scaler on train only.
- NEVER use as features (they are computed with gold, analysis only): `human_answer_agrees`,
  `retrieval_any_gold_in_evidence`, `retrieval_all_gold_in_evidence`, `match_how`, `gold_answer`, `is_correct`.

## The two "match" notions (do not confuse them)
- `verification.decision_match` (FEATURE, gold-free): the model's own program executes under FinQA's evaluator, every
  numeric literal in it is one of the model's extracted fact values, and the stated answer agrees with the program's
  result within 1% relative. Internal consistency only.
- `is_correct` (LABEL, uses gold): official-style exact match: the answer is parsed, then `round(candidate, 5) == gold
  exe_ans` (gold untouched), trying percent/decimal readings. See `person_a_finqa/answer_matching.py`.

## NLI pair construction (single source of truth: `person_a_finqa/add_nli.build_nli_pair`)
- premise    = the evidence blocks the model CITED (`nli_premise_ids`), joined with one space.
- hypothesis = `The answer to the question "<question>" is <answer>.`
- Score expected: float in [0, 1], probability of ENTAILMENT. Truncation/long-premise handling is C's call; report it.
- Real pairs for benchmarking: `python person_a_finqa/export_nli_pairs.py data/runs/<prefix> --out <file>.jsonl`.
- Attach scores without re-running the LLM: `python person_a_finqa/add_nli.py data/runs/<prefix> --nli-module <module>
  --nli-func <function>`.

## Incomplete examples
Excluded from `.records.jsonl`, never silently dropped. Reasons: `alignment:<reason>` (confidence withheld because
the answer's token logprobs could not be aligned cleanly, or Groq has no logprobs at all), `nli_missing`, `no_facts`,
`fact_value_not_numeric`. The sidecar keeps their `is_correct` so accuracy is still measurable. REPORT the exclusion
rate and the reason breakdown next to every metric.

## Splits
train -> calibrator fit; dev -> tau selection, then freeze; test -> exactly once (`run_pipeline.py` enforces
`--final-test` and refuses a second, different test run).

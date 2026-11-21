# NULL Resolution Log

Update this the day a NULL resolves. Every row needs: who resolved it, when,
what the value is, and where it's now recorded (usually `configs/locked_config.yaml`).
This is the audit trail for viva — "why did you choose X" should always have
a dated answer here, not a shrug.

| # | NULL | Owner | Status | Resolved value | Date | Notes |
|---|---|---|---|---|---|---|
| 1 | Retrieval method (BM25 vs embeddings) | C | OPEN | — | — | Week 1 CPU test |
| 2 | NLI model size | C | OPEN | — | — | Week 1 CPU test |
| 3 | LLM/API for extraction + logprobs | A | RESOLVED | Cohere Command A+ (`command-a-plus-05-2026`), trial key. Groq tested and ruled out — logprobs unsupported on every available model (gpt-oss-120b/20b, qwen3.8-27b, allam-2-7b all return `logprobs is not supported with this model`) | 2026-09-27 | Groq kept as free dev-iteration provider only (no logprobs needed for prompt tuning) |
| 4 | `raw_confidence` method (logprob vs self-consistency) | A | RESOLVED | logprob — `exp(mean(answer-span token logprobs))`. Empirically verified: exact text/logprob reconstruction, clean 4-token alignment on a test answer span | 2026-09-27 | Cohere trial key is 1,000 calls/MONTH (not /day) — treat as scarce, see llm/call_budget.py |
| 5 | `decision_match` numeric tolerance | A | RESOLVED | No tolerance; exact match after `round(pred, 5)` vs gold `exe_ans` (see `code/evaluate.py`, `eval_program`/`evaluate_result`) | 2026-09-27 | Program equality (separate metric) is symbolic via sympy, not string match. **Viva clarity note:** the official evaluator only ever runs on DSL programs, never on free-text LLM answers. Our `decision_match` reuses its round-5 exact-match *rule*, applied to our own chain: LLM free-text answer -> our normalization (`%`->decimal etc, see `person_a_finqa/test_real_extraction.py:normalize_answer`) -> round-5 comparison. This is "official-style", not literally the unmodified official evaluator on raw model output — state it that way in the report. |
| 6 | Train-split size (400 cap vs full) | C | OPEN | — | — | Week 1 latency test |
| 7 | Keep/drop `nli_entailment` feature | A+B | OPEN | — | — | Week 3 (50-ex) → confirmed Week 4 |
| 8 | Calibrator-freeze date | All | OPEN | — | — | Week 4.5 checkpoint |
| 9 | Whether frozen calibrator beats uncalibrated baseline on Domain 2 | C | OPEN | — | — | Week 6 |

Status values: OPEN / RESOLVED / RESOLVED-FALLBACK (means the primary path
failed and the pre-agreed fallback was used — that's not a failure, it's the
plan working as designed, but it must be logged as fallback, not silently
merged into "resolved").
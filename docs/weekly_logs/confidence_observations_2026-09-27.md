# Early observation: raw_confidence vs. correctness (2026-09-27)

Three consecutive real Cohere calls on the same example (ETR/2007/page_36.pdf-2,
"growth rate of debt to capital ratio 2006->2007", gold exe_ans=0.10134),
across prompt-iteration fixes to extraction.py:

| Call | answer | raw_confidence | decision_match | What changed |
|---|---|---|---|---|
| 1 | "8.3%" | 0.8268 | False | baseline — answer-first schema order, untraced value |
| 2 | "10.1%" | 0.9998 | False | reordered schema (answer last) — math now correct, but model self-rounded to 1dp |
| 3 | "10.1341%" | 0.9903 | **True** | added explicit "report full precision" instruction |

Note calls 2 and 3: **raw_confidence was higher for the WRONG answer (0.9998)
than for the CORRECT one (0.9903).** Both are near-ceiling. This is a small
sample (n=1 example, 3 calls) and not remotely a claim about model behavior
in general — but it's a clean, concrete illustration of exactly why
raw_confidence cannot be read as "probability of correctness" and why the
calibration step (Section 4, frozen Week 5) exists as a separate stage
rather than just thresholding raw_confidence directly. Worth citing in the
final report's motivation for calibration, with the caveat that it's
illustrative, not a validated finding — that needs the real 400-example run.

## Real finding, same day: decision_match passing != correct reasoning (greater() case)

AES/2001/page_43.pdf-1, gold program `greater(296, 89)`, gold answer "yes".
Model answered "yes" (decision_match: True) but cited evidence using
completely different numbers — segment revenue TOTALS in billions
($1.9B/$1.1B Caribbean, $1.7B/$1.1B South America) rather than gold's
dollar-CHANGE figures (296, 89), almost certainly narrative-text values,
not table cells. raw_confidence was notably lower here (0.622) than the
numeric examples above (0.95+), which is itself informative — but the
real issue: decision_match=True here is near-worthless as evidence of a
working pipeline, since greater() questions are binary (50% baseline) —
getting "yes" right by citing the wrong numbers proves nothing.

ACTION ITEM, before Week 3's 50-example self-check: entity_match() in
verification_rules.py currently only validates against table row labels.
It has no path to validate facts extracted from pre_text/post_text
narrative, which is where greater()-style comparisons' operands often
live. Must extend fact verification to cover narrative-sourced numbers
(e.g. fuzzy/exact match against pre_text+post_text content) before
trusting decision_match-only accuracy numbers on greater()/table-text
mixed examples. Until then, treat decision_match accuracy on the 124
greater()-op examples (2.0% of train, per Week 1 scan) as unverified.
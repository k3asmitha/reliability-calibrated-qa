# Person A -> Person C handoff (FinQA)

Person A has finished everything on the data side. C does NOT need to run the LLM, touch the Cohere key, or
understand the extraction code. Your inputs are two CSV files and one report each.

## Files you receive (from Person A, after the runs finish)
    data/runs/cohere_train_n400_seed13_k15.calibration.csv     <- fit the calibrator on THIS
    data/runs/cohere_dev_n400_seed13_k15.calibration.csv       <- choose tau on THIS
    data/runs/*.exclusions.txt                                  <- how many examples were excluded and why (report it)
(data/ is git-ignored: Person A sends these files directly, they are not in GitHub.)

Columns: id, is_correct (label), raw_confidence, retrieval_score, retrieval_margin, entity_match, unit_match,
temporal_match, nli_entailment, decision_match.  Booleans are 0/1.  Only COMPLETE examples are present, so there
are no missing values; incomplete ones are counted in the .exclusions.txt file.

## Your steps (in order)
1. Pull Person A's latest repo and run `python -m pytest -q tests` (expect everything to pass).
2. Fit the logistic-regression calibrator on the TRAIN csv. Use all 8 feature columns, not only raw_confidence
   (the locked plan's feature vector has 8; `nli_entailment` keep/drop is decided from the data, see step 4).
3. Choose tau on the DEV csv with the pre-agreed objective (max coverage s.t. selective risk <= 10%). Freeze both.
4. NLI keep/drop: Person A's `analyze_run.py` output (point-biserial r and AUROC of nli_entailment vs is_correct) is
   in the finalize log. Weak is expected for numeric claims; document the decision either way.
5. Metrics: ECE, Brier, NLL, AURC with bootstrap CIs, on dev now and on test once (Week 6).

## Things already decided (do not redo)
* NLI scores in these files were produced by the NLI function in `nli/` of the merged repo (DistilBERT MNLI,
  max 256 tokens, premise = the evidence blocks the model cited, hypothesis = 'The answer to the question "<q>" is
  <answer>.'). Do not change the NLI model after this: it must be identical on train, dev and test.
* The prompt, parser and verification rules are frozen. Please report bugs to Person A rather than editing them.
* The FinQA test split is run exactly once by Person A, AFTER you confirm the calibrator and tau are frozen.

## Where to look when something is odd
* `*.exclusions.txt`   exclusion counts by reason
* `*.errors.csv`       every wrong answer with an automatic error category
* `python person_a_finqa/show_run.py data/runs/<prefix>`   per-example detail

## Findings from the real train/dev data (Person A, Nov 22) - please use these
* Kept (complete) examples (FINAL, after the API-error retry): train 348/400 (87%), dev 355/400 (89%). Accuracy of the
  kept set: train 109/348 = 31%, dev 118/355 = 33%. The rest are listed by reason in the .exclusions.txt files. 3
  examples per split stayed as API errors (HTTP 500 after retries); they are counted as excluded and no further
  retries will be made, so these files are the FINAL data for calibration.
* IMPORTANT for the headline numbers: an example with NO usable answer (empty answer, cut-off response, no facts)
  has nothing to calibrate, but the deployed system would simply ABSTAIN on it. So when you report final coverage
  and selective risk, count those examples as abstained in the denominator (coverage = answered-and-accepted /
  ALL examples in the run), and say so. Do not silently report coverage over the kept subset only.
* NLI: entailment probability vs is_correct has point-biserial r = +0.01 (train, n=349) and -0.01 (dev, n=355);
  AUROC 0.45 / 0.47. Median score is about 0.02 for correct AND incorrect answers (a computed number such as a
  percentage is not 'entailed' by the evidence text it was computed from). Per the locked rule (Section 3/4: drop if
  near-zero) -> DROP nli_entailment from the calibrator feature vector, and report it as an expected-weak result.
  Do not fish for NLI subgroups on dev (small n, e.g. per-operation AUROC); dev is for choosing tau only.
* Signal in the other features (train / dev AUROC): raw_confidence 0.76 / 0.79, decision_match 0.66 / 0.74,
  entity_match 0.58 / 0.57, unit_match 0.57 / 0.55, temporal_match 0.55 / 0.53, retrieval_score 0.56 / 0.54,
  retrieval_margin 0.54 / 0.54. Expect the calibrator to rely mostly on raw_confidence and decision_match.
* Label: is_correct = FinQA's official strict match (comparable to published numbers). About 10 of the 36 'all
  four checks pass but wrong' examples are near-misses (e.g. 0.20228 vs gold 0.2023). Keep the official label;
  `error_taxonomy.py` counts them as near_miss_rounding so the limitation can be quantified in the writeup.

## Objective check before tau is frozen
With about 31-33% accuracy, "selective risk <= 10%" may only be reachable at very low coverage. If the dev curve shows
that, say so and (if the team agrees) pre-register a looser target BEFORE the test split is run (e.g. risk <= 20%),
and report the 10% point as well. Changing the objective after seeing test results is never allowed.

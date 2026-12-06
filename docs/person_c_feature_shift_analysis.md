# Person C — Cross-Domain Feature Distribution Analysis

## 1. Objective

Compare the seven calibration features between FinQA and Evidence Inference (EI) to identify distribution shifts that may affect zero-shot transfer of the frozen FinQA calibrator.

This is a development-only analysis.

## 2. Datasets

| Dataset | Split | Complete records |
|---|---|---:|
| FinQA | Train | 348 |
| EI | Train | 336 |

Sources:
- `data/runs/cohere_train_n400_seed13_k15.calibration.csv`
- `data/runs/person_b_ei_400/train.nli_enriched.records.jsonl`

## 3. Methodology

Compared the following seven features:

1. raw_confidence
2. retrieval_score
3. retrieval_margin
4. entity_match
5. unit_match
6. temporal_match
7. decision_match

For each feature, calculated:
- Mean and standard deviation
- Median and interquartile range
- Two-sample Kolmogorov-Smirnov (KS) statistic and p-value

The KS test compares the empirical distributions of the two datasets.

Excluded from the feature comparison:
- `id`
- `gold_answer`
- `is_correct`
- `nli_entailment`

`is_correct` was not used as a feature. NLI remains diagnostic metadata and is not part of the seven-feature vector.

## 4. Results

| Feature | FinQA mean | EI mean | KS statistic | KS p-value |
|---|---:|---:|---:|---:|
| raw_confidence | 0.7629 | 1.0000* | 0.9799 | 0.0000* |
| retrieval_score | 13.1600 | 14.5223 | 0.0888 | 0.1248 |
| retrieval_margin | 4.0617 | 2.6129 | 0.1879 | 0.0000* |
| entity_match | 0.7586 | 0.1905 | 0.5681 | 0.0000* |
| unit_match | 0.9339 | 0.9196 | 0.0143 | 1.0000 |
| temporal_match | 0.9052 | 0.9702 | 0.0651 | 0.4392 |
| decision_match | 0.3075 | 0.4464 | 0.1390 | 0.0024 |

*Values are rounded to four decimal places. The EI raw-confidence mean is not exactly 1.0.*

### 4.1 Raw confidence

EI confidence is heavily concentrated near 1.0.

Diagnostic results for 336 EI records:
- Unique values: 242
- Minimum: 0.999967874622881
- Maximum: 0.9999999602635741
- Standard deviation: 0.0000030595438518066985
- Confidence method: logprob for all 336 records

FinQA has a much broader confidence distribution (standard deviation 0.2388).

This is a substantial cross-domain feature shift. The EI confidence feature has very little variation, potentially limiting its ability to distinguish examples when the frozen FinQA calibrator is applied.

### 4.2 Entity match

The mean entity-match rate is:
- FinQA: 75.86%
- EI: 19.05%

The KS statistic is 0.5681, indicating a large distribution difference.

This may reflect domain-specific entity representation or differences in matching behavior. The distribution comparison alone cannot identify the cause.

### 4.3 Retrieval margin

EI has a lower mean retrieval margin:
- FinQA: 4.0617
- EI: 2.6129

The KS statistic is 0.1879. This indicates a distribution shift in the separation between retrieved candidates.

### 4.4 Decision match

The mean decision-match rate is:
- FinQA: 30.75%
- EI: 44.64%

The KS statistic is 0.1390. This is a detectable distribution difference, but it does not establish that EI predictions are more accurate.

### 4.5 Features with smaller observed shifts

`retrieval_score`, `unit_match`, and `temporal_match` have relatively small KS statistics. Their reported p-values do not indicate statistically significant differences at the 0.05 level.

## 5. Multiple-comparison consideration

Seven KS tests were conducted. Using a Bonferroni-adjusted significance threshold:

0.05 / 7 = 0.00714

The results indicate statistically detectable distribution differences for:
- raw_confidence
- retrieval_margin
- entity_match
- decision_match

The other three features do not meet this adjusted threshold.

P-values printed to four decimal places are rounded; values displayed as 0.0000 should not be interpreted as exactly zero.

## 6. Visualizations

Plots are stored in:

`data/runs/plots/feature_shift/`

Files:
- `raw_confidence.png`
- `raw_confidence_zoom.png`
- `retrieval_score.png`
- `retrieval_margin.png`
- `entity_match.png`
- `unit_match.png`
- `temporal_match.png`
- `decision_match.png`

The raw-confidence plots use empirical cumulative distribution functions (ECDFs) to make the concentration of EI confidence near 1.0 visible without density-scale domination.

## 7. Implications for zero-shot calibration transfer

The largest observed feature shifts are in raw confidence and entity match, followed by retrieval margin and decision match.

These shifts provide evidence of differences between the FinQA and EI development-sample feature distributions. They are relevant to investigating why a calibrator trained on FinQA may behave differently when applied to EI.

The feature comparison does not establish that any individual feature caused the observed transfer behavior. It should be interpreted alongside the frozen-calibrator transfer evaluation.

## 8. Limitations

1. The analysis uses training-split development samples, not independent test results.
2. EI contains 336 complete records from a 400-example development run.
3. The KS test identifies distribution differences, not their causes.
4. The EI raw-confidence distribution is extremely concentrated near 1.0; its generation method and implementation should be considered when interpreting the results.
5. No calibrator refitting, threshold modification, or feature selection was performed.
6. No test split was accessed.

## 9. Overall conclusion

The FinQA and EI training-sample feature distributions differ substantially, especially for raw confidence and entity match. Retrieval margin and decision match also show statistically detectable shifts after Bonferroni correction.

These findings support the investigation of feature-distribution shift as a factor in zero-shot calibration transfer. They do not independently establish causal explanations or final test-set generalization performance.

All findings are development-only.

# Person C — NLI Component Handoff

## 1. Purpose

The Natural Language Inference (NLI) component estimates whether the retrieved evidence supports the extracted answer.

It is used as one signal in the QA reliability and verification pipeline. NLI scores do not independently establish that an answer is correct.

## 2. Selected model

- Model: `huggingface/distilbert-base-uncased-finetuned-mnli`
- Architecture: DistilBERT fine-tuned on Multi-Genre Natural Language Inference (MNLI)
- Execution: Local inference
- Hardware: CPU
- Maximum sequence length: 256 tokens

### Selection rationale

The model was benchmarked against larger MNLI models using 30 real FinQA evidence-answer pairs.

It was selected provisionally based on CPU inference speed. The benchmark did not establish that it is more accurate than the larger models.

## 3. Benchmark results

| Model | Mean latency | Median | P95 |
|---|---:|---:|---:|
| DistilBERT MNLI | 68.895 ms | 62.878 ms | 118.917 ms |
| DeBERTa-v3-base MNLI | 265.250 ms | 230.992 ms | 387.313 ms |
| DeBERTa-v3-large MNLI | 1,856.108 ms | 1,805.346 ms | 3,894.804 ms |

All 30 benchmark pairs produced valid scores.

DistilBERT was approximately 3.85× faster than DeBERTa-base and 26.9× faster than DeBERTa-large based on measured mean latency.

Note: These are local benchmark measurements. The exact CPU hardware specification was not recorded in the benchmark report.

## 4. Callable interface

The integration interface is:

```python
nli_fn(premise: str, hypothesis: str) -> float
```

Inputs:

- `premise`: Retrieved evidence supporting or contradicting the extracted answer.
- `hypothesis`: The extracted answer formulated as a claim in response to the question.

Output:

- A float between 0 and 1 representing the model's entailment probability.

The output is an entailment probability—not a calibrated probability that the QA answer is correct.

## 5. Score interpretation

- Higher score: Evidence is more likely to entail the answer claim.
- Lower score: Evidence is less likely to entail the claim.
- The score alone is not a correctness guarantee.
- Contradiction and neutral probabilities are not the returned score.

The entailment class index used by the selected model is `1`, according to the benchmark implementation.

## 6. Input construction

The premise should use the cited/retrieved evidence blocks associated with the answer.

The hypothesis should express the extracted answer in the context of the original question.

Uncited evidence should not be added to the NLI premise.

## 7. Long-input handling

The benchmark used a maximum sequence length of 256 tokens.

Longer inputs are subject to truncation. Therefore:

- Evidence may be truncated when the combined premise and hypothesis exceed the model limit.
- The score may not reflect evidence omitted by truncation.
- Long evidence inputs should be monitored.
- Truncation limitations must be acknowledged during evaluation.

## 8. Implementation

The callable implementation is located in:

`nli/nli_callable.py`

Related implementation and benchmark files are located under:

`nli/`

The callable was smoke-tested successfully.

## 9. Limitations

1. Benchmark size was only 30 pairs.
2. The benchmark measured latency and successful score generation, not NLI accuracy.
3. No comprehensive accuracy comparison against larger models was conducted.
4. NLI scores should not be treated as QA correctness probabilities.
5. Truncation can affect inference quality.
6. The model is English-language and domain-general; financial reasoning is not its specialized training objective.

## 10. Recommendation

Use DistilBERT MNLI as the CPU-friendly NLI component for the current prototype.

Evaluate its contribution only on approved development data before making claims about reliability improvement. Do not access the FinQA or EI test split under the current project scope.

**Status:** NLI callable implemented and benchmarked; EI NLI enrichment integration is implemented. End-to-end EI enrichment and transfer evaluation await Person B's reconciled 400-example training-run artifacts.

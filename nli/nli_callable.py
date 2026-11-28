"""Callable adapter for Person A's add_nli.py post-processing script.

Chosen provisionally from the 30-pair CPU latency benchmark:
huggingface/distilbert-base-uncased-finetuned-mnli
"""
from nli.nli_wrapper import NLIWrapper

_MODEL_NAME = "huggingface/distilbert-base-uncased-finetuned-mnli"
_INSTANCE = None


def entailment(premise: str, hypothesis: str) -> float:
    """Return the MNLI entailment probability in [0, 1]."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = NLIWrapper(model_name=_MODEL_NAME)
    return float(_INSTANCE.entailment_score(premise, hypothesis))

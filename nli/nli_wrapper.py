"""CPU-only NLI wrapper with model-specific entailment-label detection."""
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "locked_config.yaml"
def entailment_index(id2label) -> int:
    """Return the entailment class index using its label, not its position."""
    for index, label in (id2label or {}).items():
        if "entail" in str(label).strip().lower():
            return int(index)

    raise ValueError(
        f"Could not identify the entailment class in id2label={id2label!r}"
    )

def _find_entailment_index(model_config) -> int:
    """Find the entailment class index from the model's label metadata."""
    id2label = getattr(model_config, "id2label", {}) or {}

    for index, label in id2label.items():
        if "entail" in str(label).strip().lower():
            return int(index)

    label2id = getattr(model_config, "label2id", {}) or {}
    for label, index in label2id.items():
        if "entail" in str(label).strip().lower():
            return int(index)

    # Some checkpoints only expose generic LABEL_0/LABEL_1/... labels.
    # Do not silently guess an index: a wrong class would corrupt the feature.
    raise ValueError(
        "Could not identify the entailment class from model.config.id2label "
        f"or label2id. id2label={id2label!r}, label2id={label2id!r}. "
        "Inspect the model card/config and provide an explicit mapping."
    )


class NLIWrapper:
    """Load a configured sequence-classification NLI model and score entailment."""

    def __init__(self, model_name=None):
        if model_name is None:
            with open(CONFIG_PATH, "r", encoding="utf-8") as file:
                config = yaml.safe_load(file) or {}
            model_name = (config.get("nli") or {}).get("model")

        if not model_name:
            raise ValueError(
                "NLI model is unresolved. Set nli.model in "
                "configs/locked_config.yaml or pass model_name explicitly."
            )

        self.model_name = model_name
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.entailment_index = _find_entailment_index(self.model.config)

    def entailment_score(self, premise: str, hypothesis: str) -> float:
        """Return the model's softmax probability for its entailment class."""
        if not isinstance(premise, str) or not isinstance(hypothesis, str):
            raise TypeError("premise and hypothesis must both be strings")

        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

        return float(probabilities[self.entailment_index].item())


from pathlib import Path

from person_b_ei.src.dataset_loader import load_split


DATA_DIR = Path("data/evidence_inference")


def test_training_split_loads():
    records = load_split(DATA_DIR, "train")

    assert len(records) > 0

    for record in records:
        assert record["domain"] == "evidence_inference"
        assert record["gold_answer"] in {
            "significantly increased",
            "no significant difference",
            "significantly decreased",
        }
        assert record["article_text"]
        assert record["doc_id"]
        assert record["prompt_id"]
        assert record["annotations"]

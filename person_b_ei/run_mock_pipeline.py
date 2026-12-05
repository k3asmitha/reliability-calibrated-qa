from person_b_ei.pipeline import run_split


def mock_classifier(packet, dry_run=False):
    passages = packet["retrieval"]["passages"]

    if not passages:
        return {
            "prediction_status": "incomplete",
            "incomplete_reason": "no_passages",
            "answer": None,
            "evidence": "",
            "raw_confidence": None,
        }

    return {
        "answer": "no significant difference",
        "evidence": f"Evidence from {passages[0]['passage_id']}.",
        "reasoning": "Mock prediction for pipeline validation.",
        "raw_confidence": 0.80,
        "confidence_method": "mock",
        "prediction_status": "complete",
        "incomplete_reason": None,
    }


if __name__ == "__main__":
    run_split(
        data_dir="data/evidence_inference",
        split="train",
        output_dir="data/runs/person_b_ei_mock",
        classifier_fn=mock_classifier,
        max_examples=50,
    )


from person_b_ei.pipeline import process_example


def example():
    return {
        "domain": "evidence_inference",
        "prompt_id": "test-001",
        "doc_id": "12345",
        "question": "What was the effect on blood pressure?",
        "outcome": "blood pressure",
        "intervention": "drug A",
        "comparator": "placebo",
        "article_text": "Test article",
        "gold_answer": "significantly decreased",
    }


def fake_retrieval(*args, **kwargs):
    return {
        "query": "blood pressure drug A placebo",
        "retrieved_passages": [
            {
                "rank": 1,
                "text": (
                    "Drug A significantly reduced blood pressure "
                    "compared with placebo."
                ),
                "score": 5.0,
                "start_char": 0,
                "end_char": 75,
            },
            {
                "rank": 2,
                "text": "The study also reported other clinical outcomes.",
                "score": 2.0,
                "start_char": 76,
                "end_char": 125,
            },
        ],
        "retrieval_score": 5.0,
        "retrieval_margin": 3.0,
        "retrieval_complete": True,
        "incomplete_reason": None,
    }


def fake_classifier(packet, dry_run=False):
    return {
        "answer": "significantly decreased",
        "evidence": "The finding is reported in P1.",
        "reasoning": "Drug A reduced blood pressure significantly.",
        "raw_confidence": 0.85,
        "confidence_method": "logprob",
        "prediction_status": "complete",
        "incomplete_reason": None,
    }


def test_process_example_builds_complete_schema_record(monkeypatch):
    monkeypatch.setattr(
        "person_b_ei.pipeline.retrieve_evidence",
        fake_retrieval,
    )

    record, sidecar = process_example(
        example(),
        classifier_fn=fake_classifier,
    )

    assert sidecar["status"] == "complete"
    assert record is not None
    assert record["domain"] == "evidence_inference"
    assert record["decision_procedure"]["type"] == "classification"
    assert record["decision_procedure"]["operation"] is None
    assert record["decision_procedure"]["final_answer"] == "significantly decreased"
    assert record["is_correct"] is True

    assert record["feature_order"] == [
        "raw_confidence",
        "retrieval_score",
        "retrieval_margin",
        "entity_match",
        "unit_match",
        "temporal_match",
        "decision_match",
    ]

    assert len(record["features"]) == 7
    assert record["features"]["raw_confidence"] == 0.85


def test_process_example_keeps_missing_confidence_out_of_records(monkeypatch):
    monkeypatch.setattr(
        "person_b_ei.pipeline.retrieve_evidence",
        fake_retrieval,
    )

    def classifier_without_confidence(packet, dry_run=False):
        result = fake_classifier(packet, dry_run)
        result["raw_confidence"] = None
        return result

    record, sidecar = process_example(
        example(),
        classifier_fn=classifier_without_confidence,
    )

    assert record is None
    assert sidecar["status"] == "incomplete"
    assert "missing_or_invalid_feature:raw_confidence" in sidecar["incomplete_reasons"]


def test_process_example_does_not_use_insufficient_evidence_as_prediction(monkeypatch):
    monkeypatch.setattr(
        "person_b_ei.pipeline.retrieve_evidence",
        fake_retrieval,
    )

    def insufficient_classifier(packet, dry_run=False):
        return {
            "answer": None,
            "evidence": "",
            "reasoning": "",
            "raw_confidence": None,
            "confidence_method": "logprob",
            "prediction_status": "incomplete",
            "incomplete_reason": "insufficient_evidence",
        }

    record, sidecar = process_example(
        example(),
        classifier_fn=insufficient_classifier,
    )

    assert record is None
    assert sidecar["status"] == "incomplete"
    assert "insufficient_evidence" in sidecar["incomplete_reasons"]

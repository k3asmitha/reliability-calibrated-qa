
from person_b_ei.src.evidence_processing import build_evidence_packet
from llm.ei_classification import (
    classify_evidence_packet,
    VALID_LABELS,
)


def make_packet(passages=None):
    record = {
        "domain": "evidence_inference",
        "prompt_id": "test-123",
        "doc_id": "PMC123",
        "question": "Characterize the reported difference in pain.",
        "outcome": "pain",
        "intervention": "treatment A",
        "comparator": "placebo",
    }

    retrieval_result = {
        "query": "pain treatment A placebo",
        "retrieval_score": 4.0,
        "retrieval_margin": 1.0,
        "retrieval_complete": True,
        "incomplete_reason": None,
        "retrieved_passages": passages if passages is not None else [
            {
                "rank": 1,
                "text": "Pain scores were significantly lower in treatment A.",
                "score": 4.0,
                "start_char": 100,
                "end_char": 160,
            }
        ],
    }

    return build_evidence_packet(record, retrieval_result)


def test_classifier_has_exact_dataset_labels():
    assert VALID_LABELS == {
        "significantly increased",
        "significantly decreased",
        "no significant difference",
    }


def test_empty_retrieval_returns_incomplete():
    packet = make_packet(passages=[])

    result = classify_evidence_packet(packet)

    assert result["answer"] is None
    assert result["prediction_status"] == "incomplete"
    assert result["incomplete_reason"] == "no_retrieved_passages"


def test_missing_ico_returns_incomplete():
    packet = make_packet()
    packet["ico"]["outcome"] = ""

    result = classify_evidence_packet(packet)

    assert result["answer"] is None
    assert result["prediction_status"] == "incomplete"
    assert result["incomplete_reason"] == "missing_question_or_ico"


def test_dry_run_does_not_call_api():
    packet = make_packet()

    result = classify_evidence_packet(packet, dry_run=True)

    assert result["prediction_status"] == "dry_run"
    assert result["raw_confidence"] is None
    assert result["dry_run"] is True


def test_classifier_prompt_does_not_contain_gold_label():
    packet = make_packet()
    packet["gold_answer"] = "significantly decreased"

    result = classify_evidence_packet(packet, dry_run=True)

    assert result["answer"] is None
    assert result["prediction_status"] == "dry_run"

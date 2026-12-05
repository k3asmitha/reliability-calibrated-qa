
from person_b_ei.src.evidence_processing import build_evidence_packet


def test_packet_preserves_retrieved_passages_and_offsets():
    record = {
        "domain": "evidence_inference",
        "prompt_id": "prompt-123",
        "doc_id": "PMC123",
        "question": "Characterize the reported difference.",
        "ICO": {
            "outcome": "pain",
            "intervention": "treatment A",
            "comparator": "treatment B",
        },
    }

    retrieval_result = {
        "query": "pain treatment A treatment B",
        "retrieval_score": 4.25,
        "retrieval_margin": 1.5,
        "retrieval_complete": True,
        "incomplete_reason": None,
        "retrieved_passages": [
            {
                "rank": 1,
                "text": "The treatment A group reported lower pain.",
                "score": 4.25,
                "start_char": 100,
                "end_char": 150,
            },
            {
                "rank": 2,
                "text": "Pain scores were measured at follow-up.",
                "score": 2.75,
                "start_char": 300,
                "end_char": 350,
            },
        ],
    }

    packet = build_evidence_packet(record, retrieval_result)

    assert packet["prompt_id"] == "prompt-123"
    assert packet["doc_id"] == "PMC123"
    assert packet["ico"]["outcome"] == "pain"
    assert packet["ico"]["intervention"] == "treatment A"
    assert packet["ico"]["comparator"] == "treatment B"

    passages = packet["retrieval"]["passages"]
    assert len(passages) == 2

    assert passages[0] == {
        "passage_id": "P1",
        "rank": 1,
        "text": "The treatment A group reported lower pain.",
        "score": 4.25,
        "start_char": 100,
        "end_char": 150,
    }

    assert passages[1]["passage_id"] == "P2"
    assert passages[1]["start_char"] == 300
    assert passages[1]["end_char"] == 350

    assert packet["retrieval"]["retrieval_score"] == 4.25
    assert packet["retrieval"]["retrieval_margin"] == 1.5
    assert packet["retrieval"]["retrieval_available"] is True
    assert packet["retrieval"]["retrieval_complete"] is True
    assert packet["retrieval"]["incomplete_reason"] is None


def test_packet_does_not_leak_gold_or_annotation_fields():
    record = {
        "prompt_id": "prompt-456",
        "question": "Characterize the difference.",
        "outcome": "blood pressure",
        "intervention": "drug A",
        "comparator": "placebo",
        "gold_answer": "significantly decreased",
        "annotations": [
            {"text": "This is human annotation evidence."}
        ],
        "article_text": "Full article text must not be copied.",
    }

    retrieval_result = {
        "query": "blood pressure drug A placebo",
        "retrieval_score": 3.0,
        "retrieval_margin": 0.5,
        "retrieval_complete": True,
        "incomplete_reason": None,
        "retrieved_passages": [
            {
                "rank": 1,
                "text": "Retrieved passage from the article.",
                "score": 3.0,
                "start_char": 10,
                "end_char": 50,
            }
        ],
    }

    packet = build_evidence_packet(record, retrieval_result)

    forbidden_keys = {
        "gold_answer",
        "annotations",
        "article_text",
        "label",
        "label_code",
        "valid_label",
        "valid_reasoning",
    }

    def collect_keys(value):
        if isinstance(value, dict):
            keys = set(value.keys())
            for child in value.values():
                keys.update(collect_keys(child))
            return keys

        if isinstance(value, list):
            keys = set()
            for child in value:
                keys.update(collect_keys(child))
            return keys

        return set()

    assert forbidden_keys.isdisjoint(collect_keys(packet))
    assert "human annotation evidence" not in str(packet)
    assert "Full article text must not be copied." not in str(packet)


def test_empty_retrieval_is_unavailable():
    record = {
        "prompt_id": "prompt-789",
        "question": "Characterize the difference.",
        "outcome": "mortality",
        "intervention": "treatment A",
        "comparator": "control",
    }

    retrieval_result = {
        "query": "mortality treatment A control",
        "retrieval_score": None,
        "retrieval_margin": None,
        "retrieval_complete": False,
        "incomplete_reason": "empty_query_or_article",
        "retrieved_passages": [],
    }

    packet = build_evidence_packet(record, retrieval_result)

    assert packet["retrieval"]["retrieval_available"] is False
    assert packet["retrieval"]["retrieval_complete"] is False
    assert packet["retrieval"]["incomplete_reason"] == "empty_query_or_article"
    assert packet["retrieval"]["passages"] == []


def test_packet_does_not_claim_evidence_is_adequate():
    record = {
        "prompt_id": "prompt-999",
        "question": "Characterize the difference.",
        "outcome": "readmission",
        "intervention": "treatment A",
        "comparator": "control",
    }

    retrieval_result = {
        "query": "readmission treatment A control",
        "retrieval_score": 2.0,
        "retrieval_margin": 0.25,
        "retrieval_complete": True,
        "incomplete_reason": None,
        "retrieved_passages": [
            {
                "rank": 1,
                "text": "The study methods describe the intervention.",
                "score": 2.0,
                "start_char": 0,
                "end_char": 60,
            }
        ],
    }

    packet = build_evidence_packet(record, retrieval_result)

    assert packet["retrieval"]["retrieval_available"] is True
    assert "evidence_adequate" not in packet
    assert "evidence_sufficient" not in packet

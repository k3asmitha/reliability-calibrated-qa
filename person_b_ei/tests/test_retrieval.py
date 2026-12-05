
import pytest
from person_b_ei.src.retrieval import (
    build_passages,
    build_retrieval_query,
    retrieve_evidence,
)


def sample_record():
    article = (
        "The study investigated patients with hypertension. "
        "Patients received Drug A as the intervention. "
        "The comparator group received placebo. "
        "Blood pressure was measured after twelve weeks. "
        "The intervention group showed a significant reduction "
        "in systolic blood pressure compared with placebo. "
        "Adverse events were similar between the groups. "
    ) * 30

    return {
        "article_text": article,
        "outcome": "systolic blood pressure",
        "intervention": "Drug A",
        "comparator": "placebo",
        "gold_answer": "significantly decreased",
        "annotations": [],
    }


def test_build_passages_returns_text_and_offsets():
    record = sample_record()

    passages = build_passages(
        record["article_text"],
        chunk_size=30,
        overlap=5,
    )

    assert len(passages) > 0

    for passage in passages:
        assert passage["text"]
        assert passage["start_char"] >= 0
        assert passage["end_char"] > passage["start_char"]


def test_retrieval_query_uses_ico_fields():
    record = sample_record()

    query = build_retrieval_query(record)

    assert "systolic blood pressure" in query
    assert "Drug A" in query
    assert "placebo" in query

    # Gold answer must not be part of the retrieval query.
    assert record["gold_answer"] not in query


def test_retrieval_returns_ranked_passages():
    record = sample_record()

    result = retrieve_evidence(
        record,
        top_k=5,
        chunk_size=40,
        overlap=10,
    )

    assert result["retrieval_complete"] is True
    assert len(result["retrieved_passages"]) > 0

    assert result["retrieval_score"] is not None
    assert isinstance(result["retrieval_score"], float)
    assert result["retrieval_margin"] >= 0

    scores = [
        passage["score"]
        for passage in result["retrieved_passages"]
    ]

    assert scores == sorted(scores, reverse=True)


def test_empty_article_is_incomplete():
    record = {
        "article_text": "",
        "outcome": "blood pressure",
        "intervention": "Drug A",
        "comparator": "placebo",
    }

    result = retrieve_evidence(record)

    assert result["retrieval_complete"] is False
    assert result["retrieval_score"] is None
    assert result["retrieval_margin"] is None

def test_passage_offsets_match_original_article():
    article = "One two three four five six seven eight nine ten"

    passages = build_passages(
        article,
        chunk_size=4,
        overlap=1,
    )

    for passage in passages:
        assert passage["text"] == article[
            passage["start_char"]:passage["end_char"]
        ]


def test_adjacent_passages_have_expected_overlap():
    article = "one two three four five six seven eight"

    passages = build_passages(
        article,
        chunk_size=4,
        overlap=1,
    )

    assert len(passages) >= 2

    first_tokens = passages[0]["text"].split()
    second_tokens = passages[1]["text"].split()

    assert first_tokens[-1] == second_tokens[0]


def test_build_passages_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        build_passages("Some article text", chunk_size=0)

    with pytest.raises(ValueError):
        build_passages("Some article text", chunk_size=-1)


def test_build_passages_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        build_passages("Some article text", chunk_size=10, overlap=-1)

    with pytest.raises(ValueError):
        build_passages("Some article text", chunk_size=10, overlap=10)


def test_empty_query_is_incomplete():
    record = {
        "article_text": "This article contains several words.",
        "outcome": "",
        "intervention": "",
        "comparator": "",
    }

    result = retrieve_evidence(record)

    assert result["retrieval_complete"] is False
    assert result["incomplete_reason"] == "empty_query_or_article"


def test_no_lexical_overlap_is_incomplete():
    record = {
        "article_text": (
            "Astronomy studies stars, galaxies, planets "
            "and other objects in space. "
        ) * 5,
        "outcome": "blood pressure",
        "intervention": "Drug A",
        "comparator": "placebo",
    }

    result = retrieve_evidence(record)

    assert result["retrieval_complete"] is False
    assert result["incomplete_reason"] == "no_lexical_overlap"


def test_single_passage_is_incomplete():
    record = {
        "article_text": "Drug A reduced blood pressure.",
        "outcome": "blood pressure",
        "intervention": "Drug A",
        "comparator": "placebo",
    }

    result = retrieve_evidence(
        record,
        top_k=5,
        chunk_size=180,
        overlap=40,
    )

    assert result["retrieval_complete"] is False
    assert result["incomplete_reason"] == "fewer_than_two_passages"
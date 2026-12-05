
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

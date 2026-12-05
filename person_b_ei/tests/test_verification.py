from person_b_ei.src.verification import (
    extract_cited_passage_ids,
    verify_decision_match,
    verify_ei_prediction,
)


def test_extracts_unique_passage_ids():
    assert extract_cited_passage_ids("Evidence from P1 and P2; see P1 again.") == ["1", "2"]


def test_decision_match_for_increased():
    assert verify_decision_match(
        "significantly increased",
        ["The intervention group had significantly higher outcomes."],
    ) is True


def test_decision_match_for_decreased():
    assert verify_decision_match(
        "significantly decreased",
        ["The intervention group showed a significantly lower outcome."],
    ) is True


def test_decision_match_for_no_difference():
    assert verify_decision_match(
        "no significant difference",
        ["There was no significant difference between groups."],
    ) is True


def test_unrecognized_decision_evidence_does_not_match():
    assert verify_decision_match(
        "significantly increased",
        ["The groups had similar outcomes."],
    ) is False


def test_verification_uses_only_resolved_cited_passages():
    packet = {
        "ico": {
            "outcome": "blood pressure",
            "intervention": "drug A",
            "comparator": "placebo",
        },
        "retrieval": {
            "passages": [
                {
                    "passage_id": "P1",
                    "text": "Drug A significantly reduced blood pressure compared with placebo.",
                },
                {
                    "passage_id": "P2",
                    "text": "Unrelated evidence about another intervention.",
                },
            ]
        },
    }

    prediction = {
        "answer": "significantly decreased",
        "evidence": "The relevant evidence is in P1.",
    }

    verification, diagnostics = verify_ei_prediction(packet, prediction)

    assert verification["entity_match"] is True
    assert verification["decision_match"] is True
    assert diagnostics["resolved_cited_passage_ids"] == ["P1"]
    assert diagnostics["unresolved_cited_passage_ids"] == []


def test_unresolved_citation_is_reported():
    packet = {
        "ico": {
            "outcome": "blood pressure",
            "intervention": "drug A",
            "comparator": "placebo",
        },
        "retrieval": {"passages": []},
    }

    prediction = {
        "answer": "significantly decreased",
        "evidence": "See P9.",
    }

    verification, diagnostics = verify_ei_prediction(packet, prediction)

    assert verification["entity_match"] is None
    assert verification["decision_match"] is None
    assert diagnostics["unresolved_cited_passage_ids"] == ["P9"]

def test_negated_increased_claim_does_not_match():
    assert verify_decision_match(
        "significantly increased",
        ["The intervention was not significantly higher than control."],
    ) is False


def test_negated_decreased_claim_does_not_match():
    assert verify_decision_match(
        "significantly decreased",
        ["The outcome was not significantly lower in the intervention group."],
    ) is False


def test_opposite_direction_does_not_match():
    assert verify_decision_match(
        "significantly increased",
        ["The intervention group had a significantly lower outcome."],
    ) is False


def test_no_significant_difference_matches():
    assert verify_decision_match(
        "no significant difference",
        ["There was no significant difference between the groups."],
    ) is True


def test_negated_no_difference_does_not_match():
    assert verify_decision_match(
        "no significant difference",
        ["There was not no significant difference between the groups."],
    ) is False


def test_missing_cited_passages_returns_none():
    assert verify_decision_match(
        "significantly increased",
        [],
    ) is None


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



def test_entity_match_accepts_sds_acronym():
    from person_b_ei.src.verification import verify_entity_match

    assert verify_entity_match(
        {
            "outcome": "Sheehan Disability Scale",
            "intervention": "Vortioxetine",
            "comparator": "Control",
        },
        ["SDS total score improved in the vortioxetine group versus control group."],
    ) is True


def test_entity_match_accepts_tos_la_oa_acronyms():
    from person_b_ei.src.verification import verify_entity_match

    assert verify_entity_match(
        {
            "outcome": "Total oxidant status",
            "intervention": "Laparoscopic appendectomy",
            "comparator": "Open appendectomy",
        },
        ["TOS was measured in LA and OA groups."],
    ) is True


def test_entity_match_rejects_unrelated_entities():
    from person_b_ei.src.verification import verify_entity_match

    assert verify_entity_match(
        {
            "outcome": "Blood pressure",
            "intervention": "Drug A",
            "comparator": "Placebo",
        },
        ["Drug B reduced cholesterol compared with usual care."],
    ) is False


def test_unit_match_requires_exact_unit():
    from person_b_ei.src.verification import verify_unit_match

    assert verify_unit_match(
        {"outcome": "Blood glucose 5 mg/dl"},
        ["Blood glucose was measured in mmol/l."],
    ) == 0


def test_unit_match_accepts_matching_unit():
    from person_b_ei.src.verification import verify_unit_match

    assert verify_unit_match(
        {"outcome": "Blood glucose 5 mg/dl"},
        ["Blood glucose was measured in mg/dl."],
    ) == 1


def test_temporal_match_accepts_equivalent_week_format():
    from person_b_ei.src.verification import verify_temporal_match

    assert verify_temporal_match(
        {"outcome": "Pain after 4 weeks"},
        ["Pain was assessed at week 4."],
    ) == 1


def test_temporal_match_rejects_wrong_week():
    from person_b_ei.src.verification import verify_temporal_match

    assert verify_temporal_match(
        {"outcome": "Pain after 4 weeks"},
        ["Pain was assessed at week 8."],
    ) == 0


def test_temporal_match_reads_question():
    from person_b_ei.src.verification import verify_temporal_match

    assert verify_temporal_match(
        {"outcome": "Pain"},
        ["Pain was measured after 4 weeks."],
        question="What happened after 4 weeks?",
    ) == 1


def test_alternative_significance_wording_increased():
    from person_b_ei.src.verification import verify_decision_match

    assert verify_decision_match(
        "significantly increased",
        ["The treatment group demonstrated greater improvement, "
         "which was statistically significant."],
    ) is True


def test_alternative_significance_wording_decreased():
    from person_b_ei.src.verification import verify_decision_match

    assert verify_decision_match(
        "significantly decreased",
        ["The intervention produced a significant reduction "
         "compared with control."],
    ) is True


def test_no_difference_alternative_wording():
    from person_b_ei.src.verification import verify_decision_match

    assert verify_decision_match(
        "no significant difference",
        ["The difference between groups did not reach statistical significance."],
    ) is True


def test_negation_in_previous_sentence_does_not_cancel_claim():
    from person_b_ei.src.verification import verify_decision_match

    assert verify_decision_match(
        "significantly increased",
        ["The first outcome was not significant. "
         "The second outcome was significantly higher."],
    ) is True


def test_negation_in_same_claim_blocks_positive_direction():
    from person_b_ei.src.verification import verify_decision_match

    assert verify_decision_match(
        "significantly increased",
        ["The intervention was not significantly higher than control."],
    ) is False


def test_no_difference_does_not_match_negated_claim():
    from person_b_ei.src.verification import verify_decision_match

    assert verify_decision_match(
        "no significant difference",
        ["There was a significant difference between the groups."],
    ) is False


def test_nli_placeholder_is_metadata_not_feature():
    from person_b_ei.src.verification import verify_ei_prediction
    from person_b_ei.pipeline import FEATURE_ORDER

    packet = {
        "question": "Blood pressure",
        "ico": {
            "outcome": "Blood pressure",
            "intervention": "Drug A",
            "comparator": "Placebo",
        },
        "retrieval": {
            "passages": [{
                "passage_id": "P1",
                "text": "Drug A significantly reduced blood pressure versus placebo.",
            }]
        },
    }
    prediction = {
        "answer": "significantly decreased",
        "evidence": "See P1.",
    }

    verification, _ = verify_ei_prediction(packet, prediction)

    assert verification["nli_entailment"] is None
    assert "nli_entailment" not in FEATURE_ORDER
    assert len(FEATURE_ORDER) == 7

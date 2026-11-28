import pytest
from nli.nli_wrapper import entailment_index
from person_a_finqa.error_taxonomy import categorize


def test_entailment_index_by_name_not_position():
    assert entailment_index({0: "entailment", 1: "neutral", 2: "contradiction"}) == 0
    assert entailment_index({0: "contradiction", 1: "neutral", 2: "ENTAILMENT"}) == 2
    with pytest.raises(ValueError):
        entailment_index({0: "yes", 1: "no"})


BASE = {"answer": "5", "decision_failure": None, "alignment_reason": None, "incomplete_reasons": ["nli_missing"],
        "retrieval_all_gold_in_evidence": True, "human_answer_agrees": True,
        "verification": {"entity_match": True, "unit_match": True, "temporal_match": True}}


@pytest.mark.parametrize("patch,expected", [
    ({"human_answer_agrees": False}, "label_noise_suspect"),
    ({"answer": ""}, "extraction_error"),
    ({"alignment_reason": "empty_answer"}, "extraction_error"),
    ({"decision_failure": "answer_is_step_reference"}, "extraction_error"),
    ({"decision_failure": "forward_reference:#1_in_step_0"}, "malformed_program"),
    ({"decision_failure": "table_row_not_found_or_invalid_step"}, "table_row_hallucinated"),
    ({"decision_failure": "answer_disagrees_with_program"}, "arithmetic_slip"),
    ({"retrieval_all_gold_in_evidence": False}, "evidence_error"),
    ({"verification": {"entity_match": False, "unit_match": True, "temporal_match": True}}, "entity_unit_time_error"),
    ({}, "wrong_operation"),
])
def test_categorize(patch, expected):
    assert categorize({**BASE, **patch}) == expected


def test_near_miss_rounding():                                            # real: answer 0.20228 vs gold 0.2023
    row = {**BASE, "answer": "0.20228", "record": {"gold_answer": "0.2023"}}
    assert categorize(row) == "near_miss_rounding"
    assert categorize({**BASE, "answer": "0.2", "record": {"gold_answer": "0.2023"}}) != "near_miss_rounding"

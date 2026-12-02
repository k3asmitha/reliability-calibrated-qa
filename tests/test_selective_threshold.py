import pytest
from calibration.selective_threshold import (
    select_threshold, evaluate_threshold, deployment_risk_coverage,
)


def test_incomplete_records_count_as_abstentions():
    result = select_threshold([1, 1, 0, 1], [0.9, 0.8, 0.7, 0.6],
                              max_risk=0.0, total_examples=6)
    assert result["accepted"] == 2
    assert result["coverage"] == pytest.approx(2 / 6)
    assert result["incomplete_examples"] == 2
    assert result["abstained"] == 4


def test_no_nonempty_threshold_meets_target():
    result = select_threshold([0, 1], [0.9, 0.8], max_risk=0.0, total_examples=4)
    assert result["constraint_met"] is False
    assert result["threshold"] is None
    assert result["coverage"] == 0.0


def test_evaluate_threshold():
    result = evaluate_threshold([1, 0, 1], [0.9, 0.8, 0.7], 0.8, 5)
    assert result["accepted"] == 2
    assert result["risk"] == pytest.approx(0.5)
    assert result["coverage"] == pytest.approx(0.4)


def test_deployment_curve_ends_at_complete_fraction():
    coverage, risk = deployment_risk_coverage([1, 0], [0.9, 0.8], total_examples=4)
    assert coverage[0] == 0
    assert coverage[-1] == pytest.approx(0.5)
    assert risk[-1] == pytest.approx(0.5)

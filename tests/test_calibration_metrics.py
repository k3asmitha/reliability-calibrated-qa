import numpy as np
import pytest

from calibration.metrics import (
    brier_score,
    nll,
    expected_calibration_error,
)
from calibration.bootstrap import bootstrap_ci
from calibration.comparison import compare_metric
from calibration.risk_coverage import risk_coverage, aurc


Y = [0, 1, 0, 1]
CONF = [0.2, 0.8, 0.3, 0.7]


# ==========================
# METRICS
# ==========================

def test_brier_score_known_value():
    assert brier_score(Y, CONF) == pytest.approx(0.065)


def test_nll_valid_range():
    result = nll(Y, CONF)
    assert np.isfinite(result)
    assert result >= 0


def test_ece_valid_range():
    result = expected_calibration_error(Y, CONF)
    assert 0 <= result <= 1


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        brier_score([0, 1], [0.2])


def test_metrics_reject_invalid_confidence():
    with pytest.raises(ValueError):
        brier_score([0, 1], [0.2, 1.5])


# ==========================
# BOOTSTRAP CI
# ==========================

def test_bootstrap_output_structure():
    result = bootstrap_ci(
        brier_score,
        Y,
        CONF,
        n_bootstrap=50,
        random_state=42,
    )

    assert set(result) == {
        "point_estimate",
        "lower",
        "upper",
        "confidence_level",
        "n_bootstrap",
    }

    assert result["point_estimate"] == pytest.approx(0.065)
    assert result["lower"] <= result["point_estimate"]
    assert result["upper"] >= result["point_estimate"]


def test_bootstrap_reproducibility():
    result_a = bootstrap_ci(
        brier_score,
        Y,
        CONF,
        n_bootstrap=50,
        random_state=42,
    )

    result_b = bootstrap_ci(
        brier_score,
        Y,
        CONF,
        n_bootstrap=50,
        random_state=42,
    )

    assert result_a == result_b


# ==========================
# METRIC COMPARISON
# ==========================

def test_compare_metric():
    result = compare_metric(
        brier_score,
        Y,
        CONF,
        Y,
        [0.4, 0.6, 0.4, 0.6],
    )

    assert result["domain_a"] == pytest.approx(0.065)
    assert result["domain_b"] == pytest.approx(0.16)
    assert result["difference_b_minus_a"] == pytest.approx(0.095)


# ==========================
# RISK-COVERAGE
# ==========================

def test_risk_coverage_values():
    coverage, risk = risk_coverage(Y, CONF)

    assert np.allclose(
        coverage,
        [0.25, 0.5, 0.75, 1.0],
    )

    assert np.allclose(
        risk,
        [0.0, 0.0, 1 / 3, 0.5],
    )


def test_risk_coverage_monotonic():
    coverage, risk = risk_coverage(Y, CONF)

    assert np.all(np.diff(coverage) > 0)
    assert coverage[-1] == pytest.approx(1.0)


def test_aurc_known_value():
    assert aurc(Y, CONF) == pytest.approx(
        0.14583333333333331
    )


def test_aurc_valid_range():
    result = aurc(Y, CONF)
    assert 0 <= result <= 1
import numpy as np
import pytest

from calibration.calibrator import ConfidenceCalibrator


def test_fit_predict():
    cal = ConfidenceCalibrator()
    cal.fit([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])

    result = cal.predict([0.15, 0.85])

    assert len(result) == 2
    assert np.all((result >= 0) & (result <= 1))


def test_empty_input():
    cal = ConfidenceCalibrator()
    with pytest.raises(ValueError):
        cal.fit([], [])


def test_mismatched_lengths():
    cal = ConfidenceCalibrator()
    with pytest.raises(ValueError):
        cal.fit([0.2, 0.8], [1])


def test_confidence_out_of_range():
    cal = ConfidenceCalibrator()
    with pytest.raises(ValueError):
        cal.fit([0.2, 1.5], [0, 1])


def test_nan_input():
    cal = ConfidenceCalibrator()
    with pytest.raises(ValueError):
        cal.fit([0.2, np.nan], [0, 1])


def test_single_class():
    cal = ConfidenceCalibrator()
    with pytest.raises(ValueError):
        cal.fit([0.2, 0.8], [1, 1])


def test_predict_before_fit():
    cal = ConfidenceCalibrator()
    with pytest.raises(RuntimeError):
        cal.predict([0.5])


def test_freeze_before_fit():
    cal = ConfidenceCalibrator()
    with pytest.raises(RuntimeError):
        cal.freeze()


def test_fit_after_freeze():
    cal = ConfidenceCalibrator()
    cal.fit([0.1, 0.9], [0, 1])
    cal.freeze()

    with pytest.raises(RuntimeError):
        cal.fit([0.2, 0.8], [0, 1])
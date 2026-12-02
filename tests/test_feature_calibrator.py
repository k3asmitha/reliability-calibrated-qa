import numpy as np
import pandas as pd
import pytest
from calibration.feature_calibrator import FeatureCalibrator


def test_fit_predict_dataframe_and_freeze():
    X = pd.DataFrame({"a": [0.1, 0.2, 0.8, 0.9], "b": [1, 0, 1, 0]})
    cal = FeatureCalibrator(["a", "b"]).fit(X, [0, 0, 1, 1])
    p = cal.predict(X)
    assert p.shape == (4,)
    assert np.all((p >= 0) & (p <= 1))
    cal.freeze()
    with pytest.raises(RuntimeError):
        cal.fit(X, [0, 0, 1, 1])


def test_missing_feature_rejected():
    cal = FeatureCalibrator(["a", "b"])
    with pytest.raises(ValueError, match="Missing"):
        cal.fit(pd.DataFrame({"a": [1, 2]}), [0, 1])


def test_nonfinite_rejected():
    cal = FeatureCalibrator(["a"])
    with pytest.raises(ValueError, match="NaN or infinity"):
        cal.fit([[0.1], [np.nan]], [0, 1])


def test_mismatched_and_single_class_rejected():
    cal = FeatureCalibrator(["a"])
    with pytest.raises(ValueError):
        cal.fit([[0.1], [0.9]], [1])
    with pytest.raises(ValueError, match="both correct"):
        cal.fit([[0.1], [0.9]], [1, 1])

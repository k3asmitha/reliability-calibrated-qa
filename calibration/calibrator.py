"""
Confidence calibration.
Owner: Person C.

Fit on designated training predictions.
Select threshold using development predictions.
Freeze calibrator and threshold before final testing.
Never fit on test data.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


class ConfidenceCalibrator:
    def __init__(self):
        self.model = LogisticRegression()
        self.frozen = False

    @staticmethod
    def _validate_confidence(raw_confidence):
        X = np.asarray(raw_confidence, dtype=float).reshape(-1, 1)

        if X.size == 0:
            raise ValueError("Confidence data cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("Confidence contains NaN or infinity.")

        if np.any((X < 0) | (X > 1)):
            raise ValueError("Confidence must be in [0, 1].")

        return X

    def fit(self, raw_confidence, is_correct):
        if self.frozen:
            raise RuntimeError("Calibrator is already frozen.")

        X = self._validate_confidence(raw_confidence)
        y = np.asarray(is_correct).reshape(-1)

        if len(X) != len(y):
            raise ValueError(
                "Confidence and labels must have equal lengths."
            )

        if not np.all(np.isin(y, [0, 1, False, True])):
            raise ValueError("Labels must be binary (0/1).")

        y = y.astype(int)

        if len(np.unique(y)) != 2:
            raise ValueError(
                "Training requires both correct and incorrect examples."
            )

        self.model.fit(X, y)

    def predict(self, raw_confidence):
        if not hasattr(self.model, "classes_"):
            raise RuntimeError("Calibrator has not been fitted.")

        X = self._validate_confidence(raw_confidence)

        probabilities = self.model.predict_proba(X)

        class_index = list(self.model.classes_).index(1)

        return probabilities[:, class_index]

    def freeze(self):
        if not hasattr(self.model, "classes_"):
            raise RuntimeError(
                "Cannot freeze an unfitted calibrator."
            )

        self.frozen = True
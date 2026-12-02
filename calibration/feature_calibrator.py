"""Leakage-safe, multi-feature logistic calibration for Person C.

The scaler is fitted on training data only because it is part of the sklearn
Pipeline. Feature order is explicit and must remain identical at prediction.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class FeatureCalibrator:
    def __init__(self, feature_names, random_state=42, max_iter=3000):
        names = tuple(feature_names)
        if not names or any(not isinstance(x, str) or not x for x in names):
            raise ValueError("feature_names must contain non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("feature_names must be unique")
        self.feature_names = names
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("logistic_regression", LogisticRegression(
                max_iter=max_iter, random_state=random_state
            )),
        ])
        self.fitted = False
        self.frozen = False

    def _validate_features(self, X):
        # DataFrames are accepted without importing pandas; preserve the
        # declared feature order and reject absent columns.
        if hasattr(X, "columns"):
            missing = [name for name in self.feature_names if name not in X.columns]
            if missing:
                raise ValueError(f"Missing required feature columns: {missing}")
            X = X.loc[:, list(self.feature_names)].to_numpy(dtype=float)
        else:
            X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected a 2D feature matrix with {len(self.feature_names)} columns"
            )
        if X.shape[0] == 0:
            raise ValueError("Feature data cannot be empty")
        if not np.all(np.isfinite(X)):
            raise ValueError("Features contain NaN or infinity")
        return X

    @staticmethod
    def _validate_labels(y, n):
        y = np.asarray(y).reshape(-1)
        if len(y) != n:
            raise ValueError("Features and labels must have equal lengths")
        if not np.all(np.isin(y, [0, 1, False, True])):
            raise ValueError("Labels must be binary (0/1)")
        y = y.astype(int)
        if len(np.unique(y)) != 2:
            raise ValueError("Training requires both correct and incorrect examples")
        return y

    def fit(self, X, y):
        if self.frozen:
            raise RuntimeError("Calibrator is already frozen")
        X = self._validate_features(X)
        y = self._validate_labels(y, len(X))
        self.model.fit(X, y)
        self.fitted = True
        return self

    def predict(self, X):
        if not self.fitted:
            raise RuntimeError("Calibrator has not been fitted")
        X = self._validate_features(X)
        return self.model.predict_proba(X)[:, list(self.model.classes_).index(1)]

    def freeze(self):
        if not self.fitted:
            raise RuntimeError("Cannot freeze an unfitted calibrator")
        self.frozen = True
        return self

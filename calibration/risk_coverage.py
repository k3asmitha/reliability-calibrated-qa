"""
Risk-coverage evaluation.
Owner: Person C.

Confidence is used to decide which predictions to keep.
Low-confidence predictions are progressively rejected (abstained).

Coverage = fraction of predictions retained.
Risk = error rate among retained predictions.

AURC = Area Under the Risk-Coverage curve.
Lower is better.
"""

import numpy as np


def risk_coverage(y_true, confidence):
    """
    Compute risk and coverage at every confidence threshold.

    Predictions are sorted from highest confidence to lowest confidence.

    Returns
    -------
    coverage : np.ndarray
    risk : np.ndarray
    """

    y_true = np.asarray(y_true, dtype=int)
    confidence = np.asarray(confidence, dtype=float)

    if len(y_true) != len(confidence):
        raise ValueError(
            "y_true and confidence must have the same length"
        )

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty predictions")

    order = np.argsort(-confidence)
    sorted_correct = y_true[order]

    cumulative_errors = np.cumsum(1 - sorted_correct)

    n = len(y_true)

    coverage = np.arange(1, n + 1) / n
    risk = cumulative_errors / np.arange(1, n + 1)

    return coverage, risk


def aurc(y_true, confidence):
    """
    Compute Area Under the Risk-Coverage curve.

    Lower AURC indicates better confidence ranking.
    """

    coverage, risk = risk_coverage(y_true, confidence)

    return float(np.trapezoid(risk, coverage))
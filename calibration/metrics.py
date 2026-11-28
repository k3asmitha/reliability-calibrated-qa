"""
Reliability and calibration metrics.
Owner: Person C.
"""

import numpy as np
from sklearn.metrics import log_loss


def _validate_inputs(y_true, confidence):
    y_true = np.asarray(y_true, dtype=float)
    confidence = np.asarray(confidence, dtype=float)

    if len(y_true) != len(confidence):
        raise ValueError("y_true and confidence must have the same length")

    if len(y_true) == 0:
        raise ValueError("Inputs cannot be empty")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("y_true must contain only 0 or 1")

    if np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("confidence values must be between 0 and 1")

    return y_true, confidence


def brier_score(y_true, confidence):
    y_true, confidence = _validate_inputs(y_true, confidence)

    return float(np.mean((confidence - y_true) ** 2))


def nll(y_true, confidence):
    y_true, confidence = _validate_inputs(y_true, confidence)

    confidence = np.clip(confidence, 1e-15, 1 - 1e-15)

    return float(
        log_loss(y_true, confidence, labels=[0, 1])
    )


def expected_calibration_error(y_true, confidence, n_bins=10):
    """
    Expected Calibration Error (ECE).

    Predictions are divided into confidence bins.
    The final bin includes confidence == 1.0.
    """

    y_true, confidence = _validate_inputs(y_true, confidence)

    if not isinstance(n_bins, int) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")

    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0

    for i, (lower, upper) in enumerate(zip(bins[:-1], bins[1:])):

        if i == n_bins - 1:
            # Final bin includes confidence == 1.0
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        if not np.any(mask):
            continue

        bin_confidence = np.mean(confidence[mask])
        bin_accuracy = np.mean(y_true[mask])

        bin_weight = np.sum(mask) / len(y_true)

        ece += bin_weight * abs(
            bin_accuracy - bin_confidence
        )

    return float(ece)
"""Threshold selection with deployment-level coverage denominators."""
from __future__ import annotations

import numpy as np


def _validate(y_true, confidence, total_examples):
    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(confidence, dtype=float).reshape(-1)
    if len(y) != len(p):
        raise ValueError("y_true and confidence must have the same length")
    if len(y) == 0:
        raise ValueError("Cannot select a threshold on empty predictions")
    if not np.all(np.isin(y, [0, 1, False, True])):
        raise ValueError("y_true must contain only 0 or 1")
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("confidence must be finite and in [0, 1]")
    if not isinstance(total_examples, int) or total_examples < len(y):
        raise ValueError("total_examples must be an integer >= number of complete records")
    return y.astype(int), p


def evaluate_threshold(y_true, confidence, threshold, total_examples):
    y, p = _validate(y_true, confidence, total_examples)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    accepted = p >= threshold
    n_accepted = int(accepted.sum())
    errors = int((1 - y[accepted]).sum()) if n_accepted else 0
    risk = errors / n_accepted if n_accepted else None
    coverage = n_accepted / total_examples
    return {
        "threshold": float(threshold),
        "total_examples": total_examples,
        "complete_examples": int(len(y)),
        "incomplete_examples": int(total_examples - len(y)),
        "accepted": n_accepted,
        "errors_among_accepted": errors,
        "risk": float(risk) if risk is not None else None,
        "coverage": float(coverage),
        "abstained": int(total_examples - n_accepted),
        "abstention_rate": float(1.0 - coverage),
    }


def select_threshold(y_true, confidence, max_risk=0.10, total_examples=None):
    """Maximize deployment coverage subject to selective risk <= max_risk.

    Incomplete/unanswered records are absent from y_true/confidence but remain
    in total_examples, so they count as abstentions in coverage and abstention.
    If no non-empty accepted set meets the risk constraint, returns threshold
    None and zero coverage; it does not pretend the constraint was achieved.
    """
    if not np.isfinite(max_risk) or not 0 <= max_risk <= 1:
        raise ValueError("max_risk must be in [0, 1]")
    if total_examples is None:
        total_examples = len(y_true)
    y, p = _validate(y_true, confidence, total_examples)

    best = None
    # Unique score thresholds keep tied predictions together.
    for threshold in np.unique(p):
        result = evaluate_threshold(y, p, float(threshold), total_examples)
        if result["accepted"] and result["risk"] <= max_risk:
            if best is None or result["accepted"] > best["accepted"]:
                best = result
    if best is not None:
        best["risk_target"] = float(max_risk)
        best["constraint_met"] = True
        return best

    return {
        "threshold": None,
        "total_examples": int(total_examples),
        "complete_examples": int(len(y)),
        "incomplete_examples": int(total_examples - len(y)),
        "accepted": 0,
        "errors_among_accepted": 0,
        "risk": None,
        "coverage": 0.0,
        "abstained": int(total_examples),
        "abstention_rate": 1.0,
        "risk_target": float(max_risk),
        "constraint_met": False,
    }


def deployment_risk_coverage(y_true, confidence, total_examples=None):
    """Risk-coverage curve whose x-axis uses all deployed examples.

    Unanswered/incomplete examples contribute no accepted prediction, so the
    curve ends at complete_examples / total_examples rather than 1.0.
    """
    if total_examples is None:
        total_examples = len(y_true)
    y, p = _validate(y_true, confidence, total_examples)
    order = np.argsort(-p, kind="stable")
    errors = np.cumsum(1 - y[order])
    accepted = np.arange(1, len(y) + 1)
    coverage = accepted / total_examples
    risk = errors / accepted
    # Include the origin so trapezoidal integration represents the full
    # deployment-level curve, including the initial zero-coverage point.
    return np.concatenate(([0.0], coverage)), np.concatenate(([0.0], risk))


def deployment_aurc(y_true, confidence, total_examples=None):
    coverage, risk = deployment_risk_coverage(y_true, confidence, total_examples)
    return float(np.trapezoid(risk, coverage))

"""
Bootstrap confidence intervals.
Owner: Person C.

Used for uncertainty estimates around reliability metrics.

The final project should use the frozen evaluation outputs,
not these synthetic smoke-test values.
"""

import numpy as np


def bootstrap_ci(
    metric_fn,
    y_true,
    confidence,
    n_bootstrap=1000,
    alpha=0.05,
    random_state=42,
):
    """
    Compute a percentile bootstrap confidence interval.

    Parameters
    ----------
    metric_fn : callable
        Function accepting (y_true, confidence) and returning a scalar.

    y_true : array-like
        Binary correctness labels.

    confidence : array-like
        Confidence scores in [0, 1].

    n_bootstrap : int
        Number of bootstrap resamples.

    alpha : float
        Significance level. 0.05 gives a 95% CI.

    random_state : int
        Reproducibility seed.

    Returns
    -------
    dict
        point_estimate, lower, upper
    """

    y_true = np.asarray(y_true)
    confidence = np.asarray(confidence)

    if len(y_true) != len(confidence):
        raise ValueError(
            "y_true and confidence must have the same length"
        )

    if len(y_true) == 0:
        raise ValueError("Cannot bootstrap an empty dataset")

    rng = np.random.default_rng(random_state)

    point_estimate = float(metric_fn(y_true, confidence))

    estimates = []

    n = len(y_true)

    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)

        sample_y = y_true[indices]
        sample_confidence = confidence[indices]

        estimates.append(
            metric_fn(sample_y, sample_confidence)
        )

    lower = float(np.percentile(estimates, 100 * alpha / 2))
    upper = float(np.percentile(estimates, 100 * (1 - alpha / 2)))

    return {
        "point_estimate": point_estimate,
        "lower": lower,
        "upper": upper,
        "confidence_level": 1 - alpha,
        "n_bootstrap": n_bootstrap,
    }
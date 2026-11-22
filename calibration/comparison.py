"""
Cross-domain comparison utilities.
Owner: Person C.

Used in Week 6/7 to compare reliability and calibration
between FinQA and Evidence Inference.
"""

import numpy as np


def compare_metric(metric_fn, domain_a_y, domain_a_conf,
                   domain_b_y, domain_b_conf):
    """
    Compute the same metric independently on two domains.

    Returns:
        dict containing Domain 1 and Domain 2 values
        and their difference.
    """
    a_y = np.asarray(domain_a_y)
    a_conf = np.asarray(domain_a_conf)

    b_y = np.asarray(domain_b_y)
    b_conf = np.asarray(domain_b_conf)

    if len(a_y) != len(a_conf):
        raise ValueError("Domain A y/confidence lengths must match")

    if len(b_y) != len(b_conf):
        raise ValueError("Domain B y/confidence lengths must match")

    value_a = float(metric_fn(a_y, a_conf))
    value_b = float(metric_fn(b_y, b_conf))

    return {
        "domain_a": value_a,
        "domain_b": value_b,
        "difference_b_minus_a": value_b - value_a,
    }
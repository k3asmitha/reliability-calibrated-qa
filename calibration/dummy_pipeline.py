"""
End-to-end dummy calibration pipeline.
Owner: Person C.

This is a synthetic smoke test only.
It is NOT a FinQA or Evidence Inference experiment.
"""

import numpy as np

from calibration.calibrator import ConfidenceCalibrator
from calibration.metrics import (
    brier_score,
    nll,
    expected_calibration_error,
)
from calibration.risk_coverage import risk_coverage, aurc
from calibration.bootstrap import bootstrap_ci


def run_dummy_pipeline():
    # Synthetic prediction outcomes.
    y_true = np.array([
        1, 1, 0, 1,
        0, 1, 0, 1,
        1, 0
    ])

    # Synthetic raw confidence from an imaginary QA system.
    raw_confidence = np.array([
        0.92, 0.85, 0.78, 0.74,
        0.68, 0.63, 0.55, 0.48,
        0.40, 0.30
    ])

    # ---------------------------------------------------------
    # 1. Fit calibration model
    # ---------------------------------------------------------
    calibrator = ConfidenceCalibrator()

    calibrator.fit(
        raw_confidence,
        y_true
    )

    calibrated_confidence = calibrator.predict(
        raw_confidence
    )

    # ---------------------------------------------------------
    # 2. Freeze calibrator
    # ---------------------------------------------------------
    calibrator.freeze()

    # ---------------------------------------------------------
    # 3. Calibration metrics
    # ---------------------------------------------------------
    brier = brier_score(
        y_true,
        calibrated_confidence
    )

    nll_value = nll(
        y_true,
        calibrated_confidence
    )

    ece = expected_calibration_error(
        y_true,
        calibrated_confidence
    )

    # ---------------------------------------------------------
    # 4. Risk-coverage
    # ---------------------------------------------------------
    coverage, risk = risk_coverage(
        y_true,
        calibrated_confidence
    )

    aurc_value = aurc(
        y_true,
        calibrated_confidence
    )

    # ---------------------------------------------------------
    # 5. Bootstrap CI for Brier score
    # ---------------------------------------------------------
    brier_ci = bootstrap_ci(
        brier_score,
        y_true,
        calibrated_confidence,
        n_bootstrap=1000,
        random_state=42,
    )

    # ---------------------------------------------------------
    # 6. Print results
    # ---------------------------------------------------------
    print("=" * 60)
    print("PERSON C DUMMY CALIBRATION PIPELINE")
    print("=" * 60)

    print("\nRaw confidence:")
    print(raw_confidence.tolist())

    print("\nCalibrated confidence:")
    print(calibrated_confidence.tolist())

    print("\nCalibration metrics:")
    print("Brier:", brier)
    print("NLL:", nll_value)
    print("ECE:", ece)

    print("\nRisk-Coverage:")
    print("Coverage:", coverage.tolist())
    print("Risk:", risk.tolist())
    print("AURC:", aurc_value)

    print("\nBootstrap Brier CI:")
    print(brier_ci)

    print("\nCalibrator frozen:", calibrator.frozen)


if __name__ == "__main__":
    run_dummy_pipeline()
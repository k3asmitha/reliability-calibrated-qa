"""
Generate Person C's FinQA development-set reliability and risk-coverage plots.

This script ONLY loads the frozen FinQA calibrator and existing development CSV.
It does not fit, refit, freeze, or modify any model or threshold.
Run from the repository root:
    python experiments/calibration/plot_finqa_dev.py
"""

from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
from sklearn.metrics import log_loss

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CSV_PATH = ROOT / "data/runs/cohere_dev_n400_seed13_k15.calibration.csv"
MODEL_PATH = ROOT / "data/runs/frozen_finqa_calibrator.joblib"
METADATA_PATH = ROOT / "data/runs/frozen_finqa_calibration.json"
OUTPUT_DIR = ROOT / "data/runs/plots"

FEATURES = [
    "raw_confidence",
    "retrieval_score",
    "retrieval_margin",
    "entity_match",
    "unit_match",
    "temporal_match",
    "decision_match",
]

EXPECTED_MODEL_SHA256 = (
    "c6102546f915a033e0841e11913e0926d459691c5e14d55196e62681accfee33"
)
EXPECTED_THRESHOLD = 0.6247142309429168
EXPECTED_SKLEARN = "1.9.1"
EXPECTED_TOTAL = 400
N_BINS = 10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def main() -> None:
    for path in (CSV_PATH, MODEL_PATH, METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    if sklearn.__version__ != EXPECTED_SKLEARN:
        raise RuntimeError(
            f"Expected scikit-learn {EXPECTED_SKLEARN}, "
            f"but found {sklearn.__version__}. Activate the project venv."
        )

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("status") != "FROZEN":
        raise RuntimeError("Calibration metadata does not say FROZEN.")

    actual_hash = sha256(MODEL_PATH)
    if actual_hash != EXPECTED_MODEL_SHA256:
        raise RuntimeError(
            "Frozen model SHA256 mismatch. Stop; do not replace or refit it.\n"
            f"Expected: {EXPECTED_MODEL_SHA256}\nActual:   {actual_hash}"
        )

    threshold = float(metadata["threshold_selection"]["threshold"])
    if not np.isclose(threshold, EXPECTED_THRESHOLD, rtol=0, atol=1e-12):
        raise RuntimeError(f"Unexpected frozen threshold: {threshold}")

    df = pd.read_csv(CSV_PATH)
    required = ["id", "is_correct", *FEATURES]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Development CSV is missing columns: {missing}")

    if df["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in development CSV.")

    if len(df) != 355:
        raise ValueError(
            f"Expected 355 complete development rows, found {len(df)}. "
            "Check that this is the approved dev calibration CSV."
        )

    y = pd.to_numeric(df["is_correct"], errors="raise").to_numpy(dtype=int)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("is_correct must contain only 0/1.")

    X = df.loc[:, FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values found.")

    # Load the frozen estimator; prediction only. No fitting occurs.
    calibrator = joblib.load(MODEL_PATH)
    if tuple(getattr(calibrator, "feature_names", ())) != tuple(FEATURES):
        raise RuntimeError("Loaded calibrator feature order does not match contract.")
    if not getattr(calibrator, "frozen", False):
        raise RuntimeError("Loaded calibrator is not marked frozen.")

    probabilities = np.asarray(calibrator.predict(X), dtype=float)
    if len(probabilities) != len(y) or not np.isfinite(probabilities).all():
        raise RuntimeError("Invalid calibrated probability output.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise RuntimeError("Calibrated probabilities outside [0, 1].")

    # Calibration metrics use complete rows only.
    brier = float(np.mean((probabilities - y) ** 2))
    nll = float(log_loss(y, np.clip(probabilities, 1e-15, 1 - 1e-15), labels=[0, 1]))
    ece = ece_score(y, probabilities, N_BINS)

    # Incomplete examples remain abstentions. Therefore coverage is
    # accepted_complete / original 400, not accepted_complete / 355.
    total = EXPECTED_TOTAL
    incomplete = total - len(y)
    order = np.argsort(-probabilities)
    sorted_y = y[order]
    cumulative_errors = np.cumsum(1 - sorted_y)
    accepted = np.arange(1, len(y) + 1)
    deployment_coverage = accepted / total
    selective_risk = cumulative_errors / accepted
    aurc_deployment = float(np.trapezoid(selective_risk, deployment_coverage))

    accepted_at_tau = probabilities >= threshold
    n_accepted = int(accepted_at_tau.sum())
    n_errors = int(((1 - y) * accepted_at_tau).sum())
    risk_at_tau = n_errors / n_accepted if n_accepted else float("nan")
    coverage_at_tau = n_accepted / total

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Reliability diagram: equal-width bins, complete rows only.
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    bin_confidence, bin_accuracy, bin_counts = [], [], []
    for i in range(N_BINS):
        mask = (
            (probabilities >= edges[i]) & (probabilities <= edges[i + 1])
            if i == N_BINS - 1
            else (probabilities >= edges[i]) & (probabilities < edges[i + 1])
        )
        if mask.any():
            bin_confidence.append(float(probabilities[mask].mean()))
            bin_accuracy.append(float(y[mask].mean()))
            bin_counts.append(int(mask.sum()))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.plot(
        bin_confidence,
        bin_accuracy,
        marker="o",
        linewidth=2,
        label="Frozen 7-feature calibrator",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted confidence",
        ylabel="Observed accuracy",
        title="FinQA Development Reliability Diagram",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.text(
        0.02, 0.98,
        f"Complete rows: {len(y)} / {total}\n"
        f"ECE ({N_BINS} bins): {ece:.4f}\n"
        f"Brier: {brier:.4f} | NLL: {nll:.4f}",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "alpha": 0.12},
    )
    fig.tight_layout()
    reliability_path = OUTPUT_DIR / "finqa_dev_reliability_diagram.png"
    fig.savefig(reliability_path, dpi=200)
    plt.close(fig)

    # Risk-coverage curve: x-axis uses all 400 attempted dev examples.
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(deployment_coverage, selective_risk, linewidth=2)
    ax.axvline(
        coverage_at_tau,
        linestyle="--",
        label=f"Frozen threshold τ={threshold:.6f}",
    )
    if n_accepted:
        ax.scatter([coverage_at_tau], [risk_at_tau], zorder=3, label="Frozen operating point")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Coverage (accepted / all 400 attempted examples)",
        ylabel="Selective risk (error rate among accepted)",
        title="FinQA Development Risk-Coverage Curve",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.text(
        0.02, 0.98,
        f"Complete: {len(y)} | Incomplete abstentions: {incomplete}\n"
        f"AURC (400 denominator): {aurc_deployment:.4f}\n"
        f"At frozen τ: {n_accepted}/{total} accepted, "
        f"risk={risk_at_tau:.3f}, coverage={coverage_at_tau:.3f}",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "alpha": 0.12},
    )
    fig.tight_layout()
    risk_path = OUTPUT_DIR / "finqa_dev_risk_coverage.png"
    fig.savefig(risk_path, dpi=200)
    plt.close(fig)

    print("FinQA development plots generated successfully.")
    print(f"Frozen model SHA256: {actual_hash}")
    print(f"Frozen threshold:    {threshold:.15f}")
    print(f"Rows:                {len(y)} complete + {incomplete} incomplete = {total}")
    print(f"Brier:               {brier:.6f}")
    print(f"NLL:                 {nll:.6f}")
    print(f"ECE ({N_BINS} bins):           {ece:.6f}")
    print(f"Deployment AURC:     {aurc_deployment:.6f}")
    print(f"At threshold:        {n_accepted} accepted, {n_errors} errors, "
          f"risk={risk_at_tau:.6f}, coverage={coverage_at_tau:.6f}")
    print(f"Reliability plot:    {reliability_path.relative_to(ROOT)}")
    print(f"Risk-coverage plot:  {risk_path.relative_to(ROOT)}")
    print("No model fitting, threshold selection, or artifact modification was performed.")


if __name__ == "__main__":
    main()

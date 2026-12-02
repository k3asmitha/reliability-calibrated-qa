"""Run Person C's Week-5 FinQA calibration comparisons.

Uses only Person A's train and dev calibration CSVs. It never reads test data.
Outputs a JSON report in data/runs by default.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from calibration.feature_calibrator import FeatureCalibrator
from calibration.metrics import brier_score, nll, expected_calibration_error
from calibration.risk_coverage import aurc
from calibration.bootstrap import bootstrap_ci
from calibration.selective_threshold import select_threshold, evaluate_threshold, deployment_aurc

RAW = ["raw_confidence"]
NO_NLI = [
    "raw_confidence", "retrieval_score", "retrieval_margin", "entity_match",
    "unit_match", "temporal_match", "decision_match",
]
WITH_NLI = NO_NLI[:-1] + ["nli_entailment", "decision_match"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def arrays(rows, columns):
    y = np.asarray([int(r["is_correct"]) for r in rows], dtype=int)
    X = np.asarray([[float(r[c]) for c in columns] for r in rows], dtype=float)
    return X, y


def summarize(y, p, total_examples):
    # Percentile bootstrap CIs are calculated on the complete dev examples.
    # The deployment denominator remains fixed at the original run size.
    metric_functions = {
        "brier": brier_score,
        "nll": nll,
        "ece_10_bins": lambda yy, pp: expected_calibration_error(yy, pp, n_bins=10),
        "aurc_deployment_denominator": lambda yy, pp: deployment_aurc(yy, pp, total_examples),
    }
    confidence_intervals = {
        name: bootstrap_ci(fn, y, p, n_bootstrap=1000, random_state=42)
        for name, fn in metric_functions.items()
    }
    return {
        "complete_n": int(len(y)),
        "deployment_total_n": int(total_examples),
        "brier": brier_score(y, p),
        "nll": nll(y, p),
        "ece_10_bins": expected_calibration_error(y, p, n_bins=10),
        "aurc_complete_only": aurc(y, p),
        "aurc_deployment_denominator": deployment_aurc(y, p, total_examples),
        "bootstrap_95pct_ci_n1000": confidence_intervals,
        "threshold_risk_10pct": select_threshold(y, p, 0.10, total_examples),
        "threshold_risk_20pct": select_threshold(y, p, 0.20, total_examples),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/runs/cohere_train_n400_seed13_k15.calibration.csv")
    parser.add_argument("--dev", default="data/runs/cohere_dev_n400_seed13_k15.calibration.csv")
    parser.add_argument("--train-total", type=int, default=400)
    parser.add_argument("--dev-total", type=int, default=400)
    parser.add_argument("--output", default="data/runs/person_c_finqa_calibration_report.json")
    args = parser.parse_args()

    train_rows, dev_rows = read_csv(args.train), read_csv(args.dev)
    if len(train_rows) > args.train_total or len(dev_rows) > args.dev_total:
        raise ValueError("Complete record count exceeds the supplied deployment total")

    results = {
        "protocol": "Week 5; train-fit/dev-threshold; test not accessed",
        "train": {"complete_n": len(train_rows), "deployment_total_n": args.train_total,
                    "incomplete_n": args.train_total - len(train_rows)},
        "dev": {"complete_n": len(dev_rows), "deployment_total_n": args.dev_total,
                 "incomplete_n": args.dev_total - len(dev_rows)},
        "models": {},
    }

    # Required uncalibrated raw-confidence control.
    X_dev_raw, y_dev = arrays(dev_rows, RAW)
    results["models"]["uncalibrated_raw_confidence"] = summarize(
        y_dev, X_dev_raw[:, 0], args.dev_total
    )

    for name, columns in (("calibrated_raw_only", RAW),
                          ("calibrated_7_features_no_nli", NO_NLI),
                          ("diagnostic_8_features_with_nli", WITH_NLI)):
        X_train, y_train = arrays(train_rows, columns)
        X_dev, y_dev = arrays(dev_rows, columns)
        model = FeatureCalibrator(columns).fit(X_train, y_train)
        p_dev = model.predict(X_dev)
        results["models"][name] = summarize(y_dev, p_dev, args.dev_total)
        # Do not freeze here: this is a diagnostic run, not team-approved freeze.

    results["decision_note"] = (
        "The no-NLI seven-feature model is the planned final candidate because "
        "Person A's handoff reports near-zero NLI association and the locked "
        "policy says to drop NLI. The with-NLI model is diagnostic only. "
        "No model or threshold is frozen by this script."
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {output}")
    for name, result in results["models"].items():
        t10 = result["threshold_risk_10pct"]
        t20 = result["threshold_risk_20pct"]
        print(f"\n{name}")
        print(f"  Brier={result['brier']:.4f} NLL={result['nll']:.4f} "
              f"ECE={result['ece_10_bins']:.4f} deployment-AURC={result['aurc_deployment_denominator']:.4f}")
        print(f"  risk<=10%: accepted={t10['accepted']}, coverage={t10['coverage']:.4f}, "
              f"risk={t10['risk']}, threshold={t10['threshold']}")
        print(f"  risk<=20%: accepted={t20['accepted']}, coverage={t20['coverage']:.4f}, "
              f"risk={t20['risk']}, threshold={t20['threshold']}")


if __name__ == "__main__":
    main()

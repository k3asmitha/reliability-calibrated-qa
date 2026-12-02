"""Fit and freeze Person C's approved FinQA calibrator and dev threshold.

This script reads only the supplied train/dev calibration CSVs. It does not
read test data, call external APIs, or modify the source CSVs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import joblib
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from calibration.feature_calibrator import FeatureCalibrator
from calibration.selective_threshold import select_threshold

FEATURES = [
    "raw_confidence",
    "retrieval_score",
    "retrieval_margin",
    "entity_match",
    "unit_match",
    "temporal_match",
    "decision_match",
]
EXPECTED_TRAIN_COMPLETE = 348
EXPECTED_DEV_COMPLETE = 355
EXPECTED_TOTAL = 400
MAX_RISK = 0.20
RANDOM_STATE = 42
MAX_ITER = 3000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No records found in {path}")
    required = {"id", "is_correct", *FEATURES}
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"Missing columns in {path}: {sorted(missing_columns)}")
    for index, row in enumerate(rows, start=2):
        if any(row[name] is None or row[name].strip() == "" for name in required):
            raise ValueError(f"Missing required value in {path}, CSV row {index}")
        if row["is_correct"] not in {"0", "1"}:
            raise ValueError(f"Non-binary is_correct in {path}, CSV row {index}")
        for name in FEATURES:
            value = float(row[name])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite {name} in {path}, CSV row {index}")
    return rows


def to_arrays(rows: list[dict[str, str]]):
    X = np.asarray([[float(row[name]) for name in FEATURES] for row in rows], dtype=float)
    y = np.asarray([int(row["is_correct"]) for row in rows], dtype=int)
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "data/runs/cohere_train_n400_seed13_k15.calibration.csv")
    parser.add_argument("--dev", type=Path, default=ROOT / "data/runs/cohere_dev_n400_seed13_k15.calibration.csv")
    parser.add_argument("--train-total", type=int, default=EXPECTED_TOTAL)
    parser.add_argument("--dev-total", type=int, default=EXPECTED_TOTAL)
    parser.add_argument("--model-output", type=Path, default=ROOT / "data/runs/frozen_finqa_calibrator.joblib")
    parser.add_argument("--metadata-output", type=Path, default=ROOT / "data/runs/frozen_finqa_calibration.json")
    args = parser.parse_args()

    if args.train_total != EXPECTED_TOTAL or args.dev_total != EXPECTED_TOTAL:
        raise ValueError("Approved protocol expects train-total=400 and dev-total=400")

    train_rows = read_records(args.train)
    dev_rows = read_records(args.dev)
    if len(train_rows) != EXPECTED_TRAIN_COMPLETE:
        raise ValueError(f"Expected {EXPECTED_TRAIN_COMPLETE} complete train rows; found {len(train_rows)}")
    if len(dev_rows) != EXPECTED_DEV_COMPLETE:
        raise ValueError(f"Expected {EXPECTED_DEV_COMPLETE} complete dev rows; found {len(dev_rows)}")
    train_ids = {row["id"] for row in train_rows}
    dev_ids = {row["id"] for row in dev_rows}
    if len(train_ids) != len(train_rows) or len(dev_ids) != len(dev_rows):
        raise ValueError("Duplicate record IDs found within train or dev CSV")
    overlap = train_ids & dev_ids
    if overlap:
        raise ValueError(f"Train/dev record ID overlap detected ({len(overlap)} IDs)")

    X_train, y_train = to_arrays(train_rows)
    X_dev, y_dev = to_arrays(dev_rows)

    calibrator = FeatureCalibrator(
        FEATURES, random_state=RANDOM_STATE, max_iter=MAX_ITER
    ).fit(X_train, y_train)
    dev_probability = calibrator.predict(X_dev)
    operating_point = select_threshold(
        y_dev, dev_probability, max_risk=MAX_RISK,
        total_examples=args.dev_total,
    )

    # Guard against accidentally freezing a different population/configuration.
    expected = {
        "accepted": 36,
        "errors_among_accepted": 7,
        "coverage": 0.09,
    }
    for key, expected_value in expected.items():
        if not np.isclose(operating_point[key], expected_value):
            raise RuntimeError(
                f"Approved dev operating point mismatch for {key}: "
                f"expected {expected_value}, got {operating_point[key]}"
            )
    if not operating_point["constraint_met"]:
        raise RuntimeError("The approved 20% selective-risk constraint was not met")

    calibrator.freeze()
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator, args.model_output)

    scaler = calibrator.model.named_steps["scaler"]
    logistic = calibrator.model.named_steps["logistic_regression"]
    metadata = {
        "status": "FROZEN",
        "protocol": "FinQA Week 5; train-fit/dev-threshold; test not accessed",
        "model_artifact": args.model_output.name,
        "model_sha256": sha256(args.model_output),
        "feature_names_in_order": FEATURES,
        "preprocessing": "StandardScaler fitted on train records only",
        "estimator": "sklearn Pipeline(StandardScaler, LogisticRegression)",
        "logistic_regression": {
            "class_order": logistic.classes_.tolist(),
            "coefficient_for_class_1": logistic.coef_[0].tolist(),
            "intercept_for_class_1": float(logistic.intercept_[0]),
            "random_state": RANDOM_STATE,
            "max_iter": MAX_ITER,
        },
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "var": scaler.var_.tolist(),
        },
        "training": {
            "complete_n": len(train_rows),
            "deployment_total_n": args.train_total,
            "incomplete_n_counted_as_abstentions_for_completeness": args.train_total - len(train_rows),
            "correct_n": int(y_train.sum()),
            "incorrect_n": int(len(y_train) - y_train.sum()),
            "csv": str(args.train.relative_to(ROOT)) if args.train.is_relative_to(ROOT) else str(args.train),
            "csv_sha256": sha256(args.train),
        },
        "development": {
            "complete_n": len(dev_rows),
            "deployment_total_n": args.dev_total,
            "incomplete_n_counted_as_abstentions": args.dev_total - len(dev_rows),
            "correct_n": int(y_dev.sum()),
            "incorrect_n": int(len(y_dev) - y_dev.sum()),
            "csv": str(args.dev.relative_to(ROOT)) if args.dev.is_relative_to(ROOT) else str(args.dev),
            "csv_sha256": sha256(args.dev),
        },
        "threshold_selection": {
            "objective": "maximize accepted dev examples subject to observed selective risk <= 0.20",
            "primary_max_selective_risk": MAX_RISK,
            "stricter_reference_max_selective_risk": 0.10,
            **operating_point,
            "interpretation": "Observed development-set operating point; not a guarantee of test risk or coverage.",
        },
        "test_evaluation": {
            "accessed_during_fit_or_threshold_selection": False,
            "status": "NOT RUN; Person A to run once after receiving this frozen artifact",
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    args.metadata_output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("FROZEN: approved seven-feature FinQA calibrator")
    print(f"Features: {', '.join(FEATURES)}")
    print(f"Threshold: {operating_point['threshold']:.16f}")
    print(f"Dev accepted: {operating_point['accepted']}/{args.dev_total}")
    print(f"Dev coverage: {operating_point['coverage']:.4%}")
    print(f"Dev observed selective risk: {operating_point['risk']:.4%}")
    print(f"Model: {args.model_output}")
    print(f"Metadata: {args.metadata_output}")
    print("Test data was not read.")


if __name__ == "__main__":
    main()

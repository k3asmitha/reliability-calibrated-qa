import csv
from pathlib import Path

import numpy as np

from calibration.feature_calibrator import FeatureCalibrator
from calibration.selective_threshold import select_threshold

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "raw_confidence", "retrieval_score", "retrieval_margin", "entity_match",
    "unit_match", "temporal_match", "decision_match",
]


def _read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _arrays(rows):
    X = np.asarray([[float(row[name]) for name in FEATURES] for row in rows])
    y = np.asarray([int(row["is_correct"]) for row in rows])
    return X, y


def test_approved_finqa_train_fit_dev_threshold():
    train = _read(ROOT / "data/runs/cohere_train_n400_seed13_k15.calibration.csv")
    dev = _read(ROOT / "data/runs/cohere_dev_n400_seed13_k15.calibration.csv")
    assert len(train) == 348
    assert len(dev) == 355
    assert not ({r["id"] for r in train} & {r["id"] for r in dev})

    X_train, y_train = _arrays(train)
    X_dev, y_dev = _arrays(dev)
    calibrator = FeatureCalibrator(FEATURES, random_state=42, max_iter=3000)
    calibrator.fit(X_train, y_train)
    probability = calibrator.predict(X_dev)
    result = select_threshold(y_dev, probability, max_risk=0.20, total_examples=400)

    assert result["threshold"] == 0.6247142309429168
    assert result["accepted"] == 36
    assert result["errors_among_accepted"] == 7
    assert result["risk"] == 7 / 36
    assert result["coverage"] == 36 / 400
    assert result["incomplete_examples"] == 45
    assert result["abstained"] == 364

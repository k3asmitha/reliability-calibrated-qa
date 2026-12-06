"""Evaluate EI outputs with the frozen FinQA calibrator (zero-shot transfer).

Calibration metrics use complete records only. Deployment coverage, abstention,
risk-coverage, and AURC use the full sidecar denominator, so incomplete records
remain abstentions. This script never fits or modifies a calibrator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn

from calibration.metrics import brier_score, nll, expected_calibration_error
from calibration.selective_threshold import (
    evaluate_threshold, deployment_aurc, deployment_risk_coverage,
)

EXPECTED_FROZEN_THRESHOLD = 0.6247142309429168

FEATURE_ORDER = [
    "raw_confidence", "retrieval_score", "retrieval_margin",
    "entity_match", "unit_match", "temporal_match", "decision_match",
]


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_inputs(records, sidecars):
    if not records or not sidecars:
        raise ValueError("records and sidecars must both be non-empty")
    ids = [str(r.get("prompt_id")) for r in records]
    sidecar_ids = [str(s.get("prompt_id")) for s in sidecars]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt_id in complete records")
    if len(set(sidecar_ids)) != len(sidecar_ids):
        raise ValueError("duplicate prompt_id in sidecars")
    sidecar_by_id = {str(s.get("prompt_id")): s for s in sidecars}
    missing = sorted(set(ids) - set(sidecar_by_id))
    if missing:
        raise ValueError(f"complete records missing sidecars: {missing[:5]}")
    for record in records:
        pid = str(record.get("prompt_id"))
        if record.get("domain") != "evidence_inference":
            raise ValueError(f"record {pid} is not evidence_inference")
        if record.get("feature_order") != FEATURE_ORDER:
            raise ValueError(f"record {pid} has incorrect feature_order")
        features = record.get("features")
        if not isinstance(features, dict):
            raise ValueError(f"record {pid} has no features mapping")
        if set(features) != set(FEATURE_ORDER):
            raise ValueError(
                f"record {pid} features must contain exactly the seven frozen features; "
                f"found {sorted(features)}"
            )
        if "gold_answer" in features or "is_correct" in features:
            raise ValueError(f"record {pid} leaks a gold label into the feature mapping")
        for name in FEATURE_ORDER:
            if name not in features:
                raise ValueError(f"record {pid} missing feature {name}")
            value = features[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"record {pid} has invalid numeric feature {name}")
        for name in FEATURE_ORDER[3:]:
            if features[name] not in (0, 1):
                raise ValueError(f"record {pid} verification feature {name} is not binary")
        if not isinstance(record.get("is_correct"), bool):
            raise ValueError(f"record {pid} is missing boolean is_correct")
        if not isinstance(record.get("raw_confidence"), (int, float)) or not 0 <= record["raw_confidence"] <= 1:
            raise ValueError(f"record {pid} has invalid raw_confidence")
        for name in FEATURE_ORDER[:3]:
            if not np.isclose(float(record[name]), float(features[name])):
                raise ValueError(f"record {pid} top-level {name} disagrees with feature mapping")
        verification = record.get("verification")
        if not isinstance(verification, dict):
            raise ValueError(f"record {pid} has no verification mapping")
        for name in FEATURE_ORDER[3:]:
            if not isinstance(verification.get(name), bool):
                raise ValueError(f"record {pid} verification {name} must be a JSON boolean")
            if int(verification[name]) != int(features[name]):
                raise ValueError(f"record {pid} verification {name} disagrees with feature mapping")
        nli_score = verification.get("nli_entailment")
        if (isinstance(nli_score, bool) or not isinstance(nli_score, (int, float))
                or not np.isfinite(nli_score) or not 0 <= nli_score <= 1):
            raise ValueError(f"record {pid} missing valid schema-required nli_entailment; run EI NLI enrichment first")
    complete_sidecar_ids = {
        str(s.get("prompt_id")) for s in sidecars if s.get("status") == "complete"
    }
    if set(ids) != complete_sidecar_ids:
        raise ValueError("complete records do not match sidecars marked complete")
    return len(sidecars)


def _bootstrap_ci(metric_fn, y, raw, calibrated, n_bootstrap=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    results = {"raw": [], "calibrated": []}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        for key, scores in (("raw", raw), ("calibrated", calibrated)):
            value = float(metric_fn(y[idx], scores[idx]))
            if np.isfinite(value):
                results[key].append(value)
    return {
        key: {
            "lower_95": float(np.percentile(vals, 2.5)),
            "upper_95": float(np.percentile(vals, 97.5)),
            "valid_resamples": len(vals),
            "requested_resamples": n_bootstrap,
        }
        for key, vals in results.items()
    }


def _bootstrap_deployment(metric_fn, y, scores, total, threshold=None, n_bootstrap=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        value = metric_fn(y[idx], scores[idx], total, threshold)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    if not values:
        return {"lower_95": None, "upper_95": None, "valid_resamples": 0, "requested_resamples": n_bootstrap}
    return {
        "lower_95": float(np.percentile(values, 2.5)),
        "upper_95": float(np.percentile(values, 97.5)),
        "valid_resamples": len(values),
        "requested_resamples": n_bootstrap,
    }


def evaluate_ei_transfer(records, sidecars, calibrator, threshold, n_bootstrap=1000):
    total = _validate_inputs(records, sidecars)
    y = np.asarray([int(r["is_correct"]) for r in records], dtype=int)
    raw = np.asarray([float(r["raw_confidence"]) for r in records], dtype=float)
    X = np.asarray([[float(r["features"][name]) for name in FEATURE_ORDER] for r in records], dtype=float)
    calibrated = np.asarray(calibrator.predict(X), dtype=float)
    if calibrated.shape != raw.shape or not np.all(np.isfinite(calibrated)):
        raise ValueError("frozen calibrator returned invalid predictions")
    if np.any((calibrated < 0) | (calibrated > 1)):
        raise ValueError("calibrated confidence outside [0, 1]")

    metric_functions = {
        "brier": brier_score,
        "nll": nll,
        "ece_10_bins": lambda yy, pp: expected_calibration_error(yy, pp, n_bins=10),
    }
    report = {
        "protocol": "zero-shot EI evaluation with frozen FinQA calibrator",
        "total_examples": total,
        "complete_examples": len(records),
        "incomplete_examples": total - len(records),
        "incomplete_counted_as_abstentions": True,
        "frozen_threshold": float(threshold),
        "feature_order": FEATURE_ORDER,
        "calibration_metrics_complete_records_only": {},
        "deployment_metrics_full_sidecar_denominator": {},
        "deployment_operating_point_at_frozen_threshold": {},
        "bootstrap_95_percent_ci": {},
    }

    for name, fn in metric_functions.items():
        report["calibration_metrics_complete_records_only"][name] = {
            "raw_confidence_baseline": float(fn(y, raw)),
            "frozen_calibrator": float(fn(y, calibrated)),
        }
        report["bootstrap_95_percent_ci"][name] = _bootstrap_ci(
            fn, y, raw, calibrated, n_bootstrap=n_bootstrap,
        )

    report["deployment_metrics_full_sidecar_denominator"]["aurc"] = {
        "raw_confidence_baseline": float(deployment_aurc(y, raw, total_examples=total)),
        "frozen_calibrator": float(deployment_aurc(y, calibrated, total_examples=total)),
    }
    report["deployment_metrics_full_sidecar_denominator"]["risk_coverage_curve"] = {}
    for curve_name, scores in (("raw_confidence_baseline", raw), ("frozen_calibrator", calibrated)):
        coverage, risk = deployment_risk_coverage(y, scores, total_examples=total)
        report["deployment_metrics_full_sidecar_denominator"]["risk_coverage_curve"][curve_name] = {
            "coverage": coverage.tolist(),
            "risk": risk.tolist(),
        }
    aurc_fn = lambda yy, pp: deployment_aurc(yy, pp, total_examples=total)
    report["bootstrap_95_percent_ci"]["deployment_aurc"] = _bootstrap_ci(
        aurc_fn, y, raw, calibrated, n_bootstrap=n_bootstrap,
    )

    for name, scores in (("raw_confidence_baseline", raw), ("frozen_calibrator", calibrated)):
        point = evaluate_threshold(y, scores, threshold, total_examples=total)
        report["deployment_operating_point_at_frozen_threshold"][name] = point
        risk_ci = _bootstrap_deployment(
            lambda yy, pp, t, tau: (lambda x: x["risk"])(evaluate_threshold(yy, pp, tau, t)),
            y, scores, total, threshold, n_bootstrap,
        )
        coverage_ci = _bootstrap_deployment(
            lambda yy, pp, t, tau: evaluate_threshold(yy, pp, tau, t)["coverage"],
            y, scores, total, threshold, n_bootstrap,
        )
        report["bootstrap_95_percent_ci"].setdefault("operating_point", {})[name] = {
            "risk": risk_ci,
            "coverage": coverage_ci,
        }

    report["interpretation"] = (
        "Raw and calibrated metrics use the same complete EI records. "
        "Deployment coverage and abstention use every sidecar attempt as denominator. "
        "The threshold is imported from FinQA metadata and is not selected or changed here."
    )
    return report


def load_frozen_artifact(model_path, metadata_path):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if metadata.get("status") != "FROZEN":
        raise ValueError("FinQA metadata does not declare status FROZEN")
    if metadata.get("feature_names_in_order") != FEATURE_ORDER:
        raise ValueError("frozen FinQA feature order does not match EI contract")
    recorded_sklearn = metadata.get("software", {}).get("scikit_learn")
    if recorded_sklearn != sklearn.__version__:
        raise ValueError(
            "scikit-learn version mismatch: frozen artifact requires "
            f"{recorded_sklearn}, current environment has {sklearn.__version__}"
        )
    actual_hash = _sha256(model_path)
    if actual_hash != metadata.get("model_sha256"):
        raise ValueError("frozen model SHA256 does not match metadata")
    threshold = float(metadata["threshold_selection"]["threshold"])
    if not np.isclose(threshold, EXPECTED_FROZEN_THRESHOLD, rtol=0.0, atol=1e-12):
        raise ValueError("frozen threshold differs from the approved FinQA threshold")
    model = joblib.load(model_path)
    if hasattr(model, "feature_names") and list(model.feature_names) != FEATURE_ORDER:
        raise ValueError("loaded calibrator feature order mismatch")
    if hasattr(model, "n_features_in_") and model.n_features_in_ != len(FEATURE_ORDER):
        raise ValueError("loaded model feature count mismatch")
    return model, threshold, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--sidecars", required=True)
    parser.add_argument("--model", default="data/runs/frozen_finqa_calibrator.joblib")
    parser.add_argument("--metadata", default="data/runs/frozen_finqa_calibration.json")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--split", choices=["pilot", "train", "validation"], required=True,
        help="development-only split; test evaluation is disabled by project scope",
    )
    parser.add_argument(
        "--smoke-only", action="store_true",
        help="required for all development-stage transfer checks",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if not args.smoke_only:
        parser.error("development-stage EI evaluation requires --smoke-only")
    if args.bootstrap < 1000:
        parser.error("the locked protocol requires at least 1000 bootstrap resamples")

    records = _read_jsonl(args.records)
    sidecars = _read_jsonl(args.sidecars)
    model, threshold, metadata = load_frozen_artifact(args.model, args.metadata)
    report = evaluate_ei_transfer(records, sidecars, model, threshold, args.bootstrap)
    report["split"] = args.split
    report["evaluation_status"] = (
        "SMOKE_ONLY_NOT_FINAL" if args.split == "pilot" else "DEVELOPMENT_ONLY_NOT_FINAL"
    )
    report["frozen_model_sha256"] = metadata["model_sha256"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

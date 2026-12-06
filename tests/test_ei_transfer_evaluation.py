import pytest

from experiments.calibration.evaluate_ei_transfer import evaluate_ei_transfer, FEATURE_ORDER


class DummyCalibrator:
    def predict(self, X):
        return X[:, 0] * .8


def _record(pid, confidence, correct):
    features = {
        "raw_confidence": confidence, "retrieval_score": 2.0,
        "retrieval_margin": .5, "entity_match": 1,
        "unit_match": 1, "temporal_match": 1, "decision_match": 1,
    }
    return {
        "domain": "evidence_inference", "prompt_id": str(pid),
        "feature_order": FEATURE_ORDER.copy(), "features": features,
        "raw_confidence": confidence, "retrieval_score": 2.0,
        "retrieval_margin": .5, "is_correct": bool(correct),
        "verification": {"entity_match": True, "unit_match": True,
                         "temporal_match": True, "decision_match": True,
                         "nli_entailment": .6},
    }


def _sidecar(pid, status):
    return {"prompt_id": str(pid), "status": status}


def test_transfer_uses_full_sidecar_denominator_and_frozen_tau():
    records = [_record(1, .9, True), _record(2, .8, False)]
    sidecars = [_sidecar(1, "complete"), _sidecar(2, "complete"),
                _sidecar(3, "incomplete")]
    report = evaluate_ei_transfer(records, sidecars, DummyCalibrator(),
                                  threshold=.6, n_bootstrap=1000)
    point = report["deployment_operating_point_at_frozen_threshold"]["frozen_calibrator"]
    assert report["total_examples"] == 3
    assert report["incomplete_examples"] == 1
    assert point["accepted"] == 2
    assert point["coverage"] == pytest.approx(2 / 3)
    assert point["abstained"] == 1
    assert "nll" in report["calibration_metrics_complete_records_only"]
    assert report["bootstrap_95_percent_ci"]["deployment_aurc"]["calibrated"]["requested_resamples"] == 1000
    curve = report["deployment_metrics_full_sidecar_denominator"]["risk_coverage_curve"]["frozen_calibrator"]
    assert len(curve["coverage"]) == 3
    assert curve["coverage"][-1] == pytest.approx(2 / 3)


def test_transfer_rejects_wrong_feature_order():
    record = _record(1, .9, True)
    record["feature_order"] = list(reversed(FEATURE_ORDER))
    with pytest.raises(ValueError, match="feature_order"):
        evaluate_ei_transfer([record], [_sidecar(1, "complete")],
                             DummyCalibrator(), .5, 1000)


def test_transfer_requires_nli_schema_diagnostic():
    record = _record(1, .9, True)
    del record["verification"]["nli_entailment"]
    with pytest.raises(ValueError, match="nli_entailment"):
        evaluate_ei_transfer([record], [_sidecar(1, "complete")],
                             DummyCalibrator(), .5, 1000)


def test_transfer_rejects_extra_features_including_gold_labels():
    record = _record(1, .9, True)
    record["features"]["is_correct"] = True
    with pytest.raises(ValueError, match="exactly the seven frozen features"):
        evaluate_ei_transfer([record], [_sidecar(1, "complete")],
                             DummyCalibrator(), .5, 1000)


def test_transfer_rejects_non_boolean_verification_fields():
    record = _record(1, .9, True)
    record["verification"]["entity_match"] = "true"
    with pytest.raises(ValueError, match="JSON boolean"):
        evaluate_ei_transfer([record], [_sidecar(1, "complete")],
                             DummyCalibrator(), .5, 1000)

import json
from person_a_finqa import export_for_calibration as ex


def rec(**kw):
    base = {"raw_confidence": 0.9, "retrieval_score": 5.0, "retrieval_margin": 0.4, "is_correct": True,
            "verification": {"entity_match": True, "unit_match": True, "temporal_match": False,
                             "decision_match": True, "nli_entailment": 0.7}}
    return {**base, **kw}


def test_complete_record_becomes_row():
    r = ex.feature_row(rec())
    assert r["temporal_match"] == 0 and r["decision_match"] == 1 and r["is_correct"] == 1
    assert set(ex.FEATURES) <= set(r)


def test_missing_nli_or_confidence_excluded():
    assert ex.feature_row(rec(verification={**rec()["verification"], "nli_entailment": None})) is None
    assert ex.feature_row(rec(raw_confidence=None)) is None


def test_main_writes_csv_and_exclusion_report(tmp_path, monkeypatch):
    side = tmp_path / "r.sidecar.jsonl"
    rows = [{"id": "a", "status": "complete", "record": rec()},
            {"id": "b", "status": "incomplete", "incomplete_reasons": ["nli_missing"], "record": rec()},
            {"id": "c", "status": "error"}]
    side.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "r")])
    ex.main()
    assert len((tmp_path / "r.calibration.csv").read_text().strip().splitlines()) == 2
    txt = (tmp_path / "r.exclusions.txt").read_text()
    assert "kept (complete)      : 1" in txt and "nli_missing" in txt and "error" in txt

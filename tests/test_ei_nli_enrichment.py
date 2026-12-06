import json
from pathlib import Path

import pytest

from nli.ei_enrichment import build_ei_nli_inputs, enrich_ei_records


def _record():
    return {
        "domain": "evidence_inference", "prompt_id": "42",
        "question": "Effect of X versus Y on Z?",
        "decision_procedure": {"type": "classification", "operation": None,
                               "final_answer": "significantly increased"},
        "verification": {"entity_match": True, "unit_match": 1,
                         "temporal_match": 1, "decision_match": True},
        "features": {"raw_confidence": .8, "retrieval_score": 3.0,
                     "retrieval_margin": .5, "entity_match": 1,
                     "unit_match": 1, "temporal_match": 1, "decision_match": 1},
        "feature_order": ["raw_confidence", "retrieval_score", "retrieval_margin",
                          "entity_match", "unit_match", "temporal_match", "decision_match"],
    }


def _sidecar():
    return {
        "prompt_id": "42", "status": "complete",
        "prediction": {"prediction_status": "complete",
                       "answer": "significantly increased",
                       "evidence": "P2 supports this finding."},
        "retrieval": {"retrieved_passages": [
            {"rank": 1, "text": "Uncited passage."},
            {"rank": 2, "text": "Cited passage with relevant result."},
        ]},
    }


def test_build_inputs_uses_only_cited_passages():
    premise, hypothesis = build_ei_nli_inputs(_record(), _sidecar())
    assert premise == "Cited passage with relevant result."
    assert "significantly increased" in hypothesis


def test_build_inputs_rejects_unresolved_citations():
    sidecar = _sidecar()
    sidecar["prediction"]["evidence"] = "P9"
    with pytest.raises(ValueError, match="cannot be resolved"):
        build_ei_nli_inputs(_record(), sidecar)


def test_enrichment_adds_diagnostic_without_changing_feature_vector(tmp_path):
    records = tmp_path / "records.jsonl"
    sidecars = tmp_path / "sidecars.jsonl"
    output = tmp_path / "enriched.jsonl"
    record = _record()
    records.write_text(json.dumps(record) + "\n", encoding="utf-8")
    sidecars.write_text(json.dumps(_sidecar()) + "\n", encoding="utf-8")
    result = enrich_ei_records(records, sidecars, output,
                               nli_fn=lambda premise, hypothesis: .73)
    enriched = json.loads(output.read_text(encoding="utf-8"))
    assert result["records"] == 1
    assert enriched["verification"]["nli_entailment"] == .73
    assert enriched["verification"]["unit_match"] is True
    assert enriched["features"] == record["features"]
    assert enriched["feature_order"] == record["feature_order"]

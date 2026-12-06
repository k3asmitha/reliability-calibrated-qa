"""Attach the shared NLI diagnostic to complete EI records.

NLI is required by the frozen v2 record schema, but is NOT part of the
seven-feature frozen FinQA calibrator input. Only passages cited by the EI
classifier are used as the NLI premise.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Callable


CITATION_RE = re.compile(r"\bP(\d+)\b", flags=re.IGNORECASE)


def build_ei_nli_inputs(record: dict, sidecar: dict) -> tuple[str, str]:
    if str(record.get("prompt_id")) != str(sidecar.get("prompt_id")):
        raise ValueError("record and sidecar prompt_id do not match")
    prediction = sidecar.get("prediction") or {}
    if prediction.get("prediction_status") != "complete":
        raise ValueError("NLI enrichment requires a complete prediction")
    answer = record.get("decision_procedure", {}).get("final_answer")
    if not answer or prediction.get("answer") != answer:
        raise ValueError("record answer and sidecar prediction do not match")

    cited_ids = list(dict.fromkeys(CITATION_RE.findall(prediction.get("evidence", ""))))
    if not cited_ids:
        raise ValueError("prediction contains no cited passage IDs")

    retrieved = (sidecar.get("retrieval") or {}).get("retrieved_passages") or []
    passages_by_id = {
        str(p.get("rank")): p.get("text", "")
        for p in retrieved
        if p.get("rank") is not None and isinstance(p.get("text"), str)
    }
    missing = [pid for pid in cited_ids if pid not in passages_by_id]
    if missing:
        raise ValueError(f"cited passage IDs cannot be resolved: {missing}")

    premise = "\n\n".join(passages_by_id[pid] for pid in cited_ids)
    question = record.get("question", "")
    hypothesis = f'The answer to the question "{question}" is {answer}.'
    return premise, hypothesis


def enrich_ei_records(records_path, sidecar_path, output_path,
                      nli_fn: Callable[[str, str], float] | None = None):
    """Write schema-complete records with NLI diagnostics; never alter features."""
    if nli_fn is None:
        from nli.nli_callable import entailment
        nli_fn = entailment
    records_path, sidecar_path, output_path = map(Path, (records_path, sidecar_path, output_path))
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sidecars = [json.loads(line) for line in sidecar_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sidecar_by_id = {}
    for sidecar in sidecars:
        pid = str(sidecar.get("prompt_id"))
        if pid in sidecar_by_id:
            raise ValueError(f"duplicate sidecar prompt_id: {pid}")
        sidecar_by_id[pid] = sidecar

    enriched = []
    for source_record in records:
        record = copy.deepcopy(source_record)
        pid = str(record.get("prompt_id"))
        if pid not in sidecar_by_id:
            raise ValueError(f"missing sidecar for prompt_id {pid}")
        premise, hypothesis = build_ei_nli_inputs(record, sidecar_by_id[pid])
        score = float(nli_fn(premise, hypothesis))
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"NLI score out of range for prompt_id {pid}: {score}")
        verification = record.setdefault("verification", {})
        # Schema v2 declares match fields as JSON booleans. EI's feature
        # contract stores the corresponding calibrator inputs as numeric 0/1.
        for name in ("entity_match", "unit_match", "temporal_match", "decision_match"):
            value = verification.get(name)
            if value in (0, 1, False, True):
                verification[name] = bool(value)
        verification["nli_entailment"] = score
        # Keep the exact seven-feature vector unchanged.
        enriched.append(record)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in enriched:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"records": len(enriched), "output": str(output_path)}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, help="Person B complete EI records JSONL")
    parser.add_argument("--sidecars", required=True, help="Matching EI sidecar JSONL")
    parser.add_argument("--output", required=True, help="Output enriched JSONL")
    args = parser.parse_args()
    result = enrich_ei_records(args.records, args.sidecars, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

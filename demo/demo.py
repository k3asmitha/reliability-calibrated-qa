
"""Offline replay demo for the Reliability-Calibrated QA Pipeline.

Uses saved pipeline records and the frozen FinQA calibrator.
No LLM/API calls. Never fits or modifies the calibrator.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_RECORDS = (
    ROOT / "data/runs/person_b_ei_400/train.nli_enriched.records.jsonl"
)
CALIBRATOR_PATH = ROOT / "data/runs/frozen_finqa_calibrator.joblib"
METADATA_PATH = ROOT / "data/runs/frozen_finqa_calibration.json"

EXPECTED_THRESHOLD = 0.6247142309429168

EXPECTED_FEATURES = [
    "raw_confidence",
    "retrieval_score",
    "retrieval_margin",
    "entity_match",
    "unit_match",
    "temporal_match",
    "decision_match",
]


def load_record(path, index):
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if not records:
        raise ValueError("No records found.")

    if index < 0 or index >= len(records):
        raise IndexError(
            f"Record index {index} is invalid. Available: 0–{len(records)-1}"
        )

    return records[index]


def load_frozen_calibrator():
    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    if metadata.get("status") != "FROZEN":
        raise RuntimeError("Calibration metadata is not marked FROZEN.")

    threshold = metadata["threshold_selection"]["threshold"]
    if not np.isclose(threshold, EXPECTED_THRESHOLD):
        raise RuntimeError("Frozen threshold does not match expected value.")

    artifact_hash = hashlib.sha256(
        CALIBRATOR_PATH.read_bytes()
    ).hexdigest()

    if artifact_hash != metadata["model_sha256"]:
        raise RuntimeError("Calibrator SHA256 verification failed.")

    calibrator = joblib.load(CALIBRATOR_PATH)

    if not calibrator.fitted or not calibrator.frozen:
        raise RuntimeError("Calibrator is not fitted and frozen.")

    if list(calibrator.feature_names) != EXPECTED_FEATURES:
        raise RuntimeError("Calibrator feature order mismatch.")

    return calibrator, threshold


def run_demo(record_path, index):
    record = load_record(record_path, index)
    calibrator, threshold = load_frozen_calibrator()

    # Validate record feature contract.
    if record.get("feature_order") != EXPECTED_FEATURES:
        raise ValueError("Record feature order mismatch.")

    features = record.get("features", {})
    if list(features.keys()) != EXPECTED_FEATURES:
        raise ValueError("Record feature keys/order mismatch.")

    values = np.asarray(
        [[features[name] for name in EXPECTED_FEATURES]],
        dtype=float,
    )

    if not np.isfinite(values).all():
        raise ValueError("Record contains invalid feature values.")

    # Apply frozen calibrator. No fitting occurs here.
    calibrated_confidence = float(calibrator.predict(values)[0])

    print("\n" + "=" * 65)
    print("RELIABILITY-CALIBRATED QA PIPELINE — OFFLINE REPLAY")
    print("=" * 65)

    print("\nDOMAIN:", record.get("domain"))
    print("PROMPT ID:", record.get("prompt_id"))
    print("\nQUESTION:")
    print(record.get("question", "Not available"))

    print("\nRETRIEVED EVIDENCE:")
    for i, evidence in enumerate(record.get("evidence", []), 1):
        print(f"\n[{i}] Document: {evidence.get('doc_id')}")
        print("Text:", evidence.get("text", ""))
        print("Retrieval score:", evidence.get("sim_score"))

    decision = record.get("decision_procedure", {})
    print("\nDECISION:")
    print("Type:", decision.get("type"))
    print("Operation:", decision.get("operation"))
    print("Predicted answer:", decision.get("final_answer"))

    verification = record.get("verification", {})
    print("\nVERIFICATION:")
    for name in [
        "entity_match",
        "unit_match",
        "temporal_match",
        "decision_match",
    ]:
        print(f"{name}: {verification.get(name)}")

    print(
        "NLI entailment (diagnostic only):",
        verification.get("nli_entailment"),
    )

    print("\nCALIBRATION:")
    print("Raw confidence:", record.get("raw_confidence"))
    print("Calibrated confidence:", round(calibrated_confidence, 6))
    print("Frozen FinQA threshold:", threshold)

    outcome = (
        "ANSWER"
        if calibrated_confidence >= threshold
        else "ABSTAIN"
    )

    print("\n" + "=" * 65)
    print("FINAL OUTCOME:", outcome)

    if outcome == "ANSWER":
        print("Answer:", decision.get("final_answer"))
    else:
        print("The system abstains because calibrated confidence is below threshold.")

    print("=" * 65)
    print("\nOFFLINE REPLAY — no API calls and no model fitting.")
    print("Gold labels were not used to make the prediction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay a saved QA record through the frozen calibrator."
    )
    parser.add_argument(
        "--records",
        type=Path,
        default=DEFAULT_RECORDS,
        help="Path to a saved JSONL record file.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Zero-based record index.",
    )

    args = parser.parse_args()

    if not args.records.is_absolute():
        args.records = ROOT / args.records

    run_demo(args.records, args.index)

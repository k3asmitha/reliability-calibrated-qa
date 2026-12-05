import json
import math
from pathlib import Path

from person_b_ei.src.dataset_loader import load_split
from person_b_ei.src.retrieval import retrieve_evidence
from person_b_ei.src.evidence_processing import build_evidence_packet
from person_b_ei.src.verification import verify_ei_prediction
from llm.ei_classification import classify_evidence_packet


FEATURE_ORDER = [
    "raw_confidence",
    "retrieval_score",
    "retrieval_margin",
    "entity_match",
    "unit_match",
    "temporal_match",
    "decision_match",
]


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _json_safe(value):
    """Convert common NumPy/Pandas values into JSON-compatible values."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(_json_safe(row), ensure_ascii=False) + "\n")


def process_example(
    example,
    classifier_fn=None,
    top_k=10,
    chunk_size=180,
    overlap=40,
    dry_run=False,
):
    """
    Run one EI example through retrieval, evidence processing,
    classification, verification, and schema-v2 record construction.

    Gold information is accessed only after classification and
    gold-free verification have finished.
    """
    if classifier_fn is None:
        classifier_fn = classify_evidence_packet

    prompt_id = str(example.get("prompt_id", "unknown"))

    sidecar = {
        "domain": "evidence_inference",
        "prompt_id": prompt_id,
        "doc_id": example.get("doc_id"),
        "status": "incomplete",
        "incomplete_reasons": [],
    }

    try:
        retrieval = retrieve_evidence(
            example,
            top_k=top_k,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        packet = build_evidence_packet(example, retrieval)

        # The classifier receives only the gold-free evidence packet.
        prediction = classifier_fn(packet, dry_run=dry_run)

        sidecar["retrieval"] = retrieval
        sidecar["prediction"] = prediction

        if prediction.get("prediction_status") != "complete":
            reason = prediction.get(
                "incomplete_reason",
                prediction.get("prediction_status", "classification_incomplete"),
            )
            sidecar["incomplete_reasons"].append(str(reason))

        verification, verification_diagnostics = verify_ei_prediction(
            packet,
            prediction,
        )

        sidecar["verification"] = verification
        sidecar["verification_diagnostics"] = verification_diagnostics

        if verification_diagnostics["unresolved_cited_passage_ids"]:
            sidecar["incomplete_reasons"].append(
                "unresolved_cited_passage_ids"
            )

        if verification_diagnostics["cited_passage_count"] == 0:
            sidecar["incomplete_reasons"].append("no_resolved_cited_evidence")

        confidence = prediction.get("raw_confidence")
        retrieval_score = retrieval.get("retrieval_score")
        retrieval_margin = retrieval.get("retrieval_margin")

        values = {
            "raw_confidence": confidence,
            "retrieval_score": retrieval_score,
            "retrieval_margin": retrieval_margin,
            "entity_match": verification.get("entity_match"),
            "unit_match": verification.get("unit_match"),
            "temporal_match": verification.get("temporal_match"),
            "decision_match": verification.get("decision_match"),
        }

        for name, value in values.items():
            if name in ("entity_match", "unit_match", "temporal_match", "decision_match"):
                if value not in (0, 1, False, True):
                    sidecar["incomplete_reasons"].append(
                        f"missing_or_invalid_feature:{name}"
                    )
            elif not _is_number(value):
                sidecar["incomplete_reasons"].append(
                    f"missing_or_invalid_feature:{name}"
                )

        if prediction.get("prediction_status") != "complete":
            sidecar["incomplete_reasons"].append("prediction_not_complete")

        # Deduplicate reasons while preserving order.
        sidecar["incomplete_reasons"] = list(
            dict.fromkeys(sidecar["incomplete_reasons"])
        )

        if sidecar["incomplete_reasons"]:
            sidecar["status"] = "incomplete"
            return None, _json_safe(sidecar)

        # Construct the feature mapping in the locked EI feature order.
        features = {
            name: int(values[name]) if name.endswith("_match") else float(values[name])
            for name in FEATURE_ORDER
        }

        evidence = []
        for passage in packet["retrieval"]["passages"]:
            evidence.append({
                "doc_id": str(example.get("doc_id", "")),
                "text": passage["text"],
                "span": [
                    passage.get("start_char"),
                    passage.get("end_char"),
                ],
                "sim_score": passage.get("score"),
            })

        answer = prediction["answer"]
        gold_answer = str(example.get("gold_answer", "")).strip().lower()

        record = {
            "domain": "evidence_inference",
            "prompt_id": prompt_id,
            "question": example.get("question", ""),
            "evidence": evidence,
            "retrieval_score": float(retrieval_score),
            "retrieval_margin": float(retrieval_margin),
            "facts": [],
            "decision_procedure": {
                "type": "classification",
                "operation": None,
                "final_answer": answer,
            },
            "raw_confidence": float(confidence),
            "confidence_method": prediction.get(
                "confidence_method", "logprob"
            ),
            "verification": verification,
            "features": features,
            "feature_order": FEATURE_ORDER.copy(),
            "gold_answer": gold_answer,
            "is_correct": answer == gold_answer,
        }

        sidecar["status"] = "complete"
        sidecar["incomplete_reasons"] = []
        sidecar["is_correct"] = answer == gold_answer

        return _json_safe(record), _json_safe(sidecar)

    except Exception as exc:
        sidecar["status"] = "error"
        sidecar["incomplete_reasons"].append(
            f"{type(exc).__name__}: {exc}"
        )
        return None, _json_safe(sidecar)


def run_split(
    data_dir,
    split="train",
    output_dir="data/runs/person_b_ei",
    classifier_fn=None,
    top_k=10,
    max_examples=None,
    dry_run=False,
):
    """Run a complete dataset split and write records plus sidecar JSONL."""
    examples = load_split(data_dir, split=split)

    if max_examples is not None:
        examples = examples[:max_examples]

    records = []
    sidecars = []

    total = len(examples)

    for index, example in enumerate(examples, start=1):
        record, sidecar = process_example(
            example,
            classifier_fn=classifier_fn,
            top_k=top_k,
            dry_run=dry_run,
        )

        sidecars.append(sidecar)

        if record is not None:
            records.append(record)

        if index % 10 == 0 or index == total:
            print(
                f"[{split}] processed {index}/{total} | "
                f"complete={len(records)} | "
                f"incomplete={len(sidecars) - len(records)}"
            )

    output_dir = Path(output_dir)
    records_path = output_dir / f"{split}.records.jsonl"
    sidecar_path = output_dir / f"{split}.sidecar.jsonl"

    _write_jsonl(records_path, records)
    _write_jsonl(sidecar_path, sidecars)

    summary = {
        "split": split,
        "total_examples": total,
        "complete_records": len(records),
        "incomplete_or_error": total - len(records),
        "records_path": str(records_path),
        "sidecar_path": str(sidecar_path),
        "dry_run": dry_run,
    }

    print(json.dumps(summary, indent=2))
    return summary

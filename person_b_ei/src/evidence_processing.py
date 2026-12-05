
from __future__ import annotations

from typing import Any


def _get_ico_value(record: dict[str, Any], field: str) -> str:
    """
    Read an ICO field whether it is stored directly on the record
    or inside record["ICO"].
    """
    value = record.get(field)

    if value is None:
        ico = record.get("ICO", {})
        if isinstance(ico, dict):
            value = ico.get(field)

    return "" if value is None else str(value).strip()


def build_evidence_packet(
    record: dict[str, Any],
    retrieval_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a gold-free evidence packet for downstream classification
    and verification.

    Retrieved passage text, rank, score, and character offsets are
    preserved. Retrieval availability is not evidence adequacy.
    """
    retrieved = retrieval_result.get("retrieved_passages", [])

    passages = []
    for index, passage in enumerate(retrieved, start=1):
        text = passage.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        rank = passage.get("rank", index)

        passages.append(
            {
                "passage_id": f"P{rank}",
                "rank": rank,
                "text": text,
                "score": passage.get("score"),
                "start_char": passage.get("start_char"),
                "end_char": passage.get("end_char"),
            }
        )

    retrieval_available = len(passages) > 0

    packet = {
        "domain": record.get("domain", "evidence_inference"),
        "prompt_id": record.get("prompt_id"),
        "doc_id": record.get("doc_id"),
        "question": record.get("question", ""),
        "ico": {
            "outcome": _get_ico_value(record, "outcome"),
            "intervention": _get_ico_value(record, "intervention"),
            "comparator": _get_ico_value(record, "comparator"),
        },
        "retrieval": {
            "query": retrieval_result.get("query", ""),
            "retrieval_available": retrieval_available,
            "retrieval_score": retrieval_result.get("retrieval_score"),
            "retrieval_margin": retrieval_result.get("retrieval_margin"),
            "retrieval_complete": retrieval_result.get(
                "retrieval_complete", False
            ),
            "incomplete_reason": retrieval_result.get("incomplete_reason"),
            "passages": passages,
        },
    }

    return packet

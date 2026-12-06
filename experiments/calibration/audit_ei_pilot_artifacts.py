#!/usr/bin/env python3
"""Audit the supplied EI 10-example pilot artifacts without modifying them.

Run from the repository root:
  python scripts/audit_ei_pilot_artifacts.py

Optional paths:
  --sidecars data/runs/person_b_ei_live_pilot/train_10.sidecar.jsonl
  --records data/runs/person_b_ei_live_pilot/train_10.records.jsonl
  --enriched data/runs/person_b_ei_live_pilot/train_10.nli_enriched.records.jsonl
  --cache data/cache/cohere_responses.jsonl
  --output data/runs/person_b_ei_live_pilot/reconciliation_report.json

This script reports what is present. It does not invent missing attempts or
reconstruct retries from a cache that only stores one response per prompt.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

EXPECTED = {
    "unique_prompts": 10,
    "reported_attempts_including_retries": 13,
    "complete_predictions": 9,
    "incomplete_predictions": 1,
}


def read_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def ids(rows):
    return [str(row.get("prompt_id")) for row in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sidecars", type=Path,
                    default=Path("data/runs/person_b_ei_live_pilot/train_10.sidecar.jsonl"))
    ap.add_argument("--records", type=Path,
                    default=Path("data/runs/person_b_ei_live_pilot/train_10.records.jsonl"))
    ap.add_argument("--enriched", type=Path,
                    default=Path("data/runs/person_b_ei_live_pilot/train_10.nli_enriched.records.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/cohere_responses.jsonl"))
    ap.add_argument("--output", type=Path,
                    default=Path("data/runs/person_b_ei_live_pilot/reconciliation_report.json"))
    args = ap.parse_args()

    sidecars = read_jsonl(args.sidecars)
    records = read_jsonl(args.records)
    enriched = read_jsonl(args.enriched)
    cache = read_jsonl(args.cache) if args.cache.exists() else []

    side_ids, record_ids, enriched_ids = ids(sidecars), ids(records), ids(enriched)
    side_counts = Counter(side_ids)
    record_counts = Counter(record_ids)
    enriched_counts = Counter(enriched_ids)

    complete_side_ids = {
        str(s.get("prompt_id")) for s in sidecars if s.get("status") == "complete"
    }
    incomplete_side_ids = {
        str(s.get("prompt_id")) for s in sidecars if s.get("status") != "complete"
    }
    correct = sum(r.get("is_correct") is True for r in records)
    incorrect = sum(r.get("is_correct") is False for r in records)

    ei_cache_ids = []
    for item in cache:
        key = str(item.get("key", ""))
        match = re.match(r"^ei:([^|]+)\|", key)
        if match:
            ei_cache_ids.append(match.group(1))

    checks = {
        "sidecar_ids_unique": len(side_ids) == len(set(side_ids)),
        "record_ids_unique": len(record_ids) == len(set(record_ids)),
        "enriched_ids_unique": len(enriched_ids) == len(set(enriched_ids)),
        "records_match_complete_sidecars": set(record_ids) == complete_side_ids,
        "enriched_ids_match_records": set(enriched_ids) == set(record_ids),
        "sidecar_count_matches_reported_unique_prompts": len(set(side_ids)) == EXPECTED["unique_prompts"],
        "attempt_retry_trace_available": False,
        "complete_count_matches_report": len(records) == EXPECTED["complete_predictions"],
        "incomplete_count_matches_report": len(incomplete_side_ids) == EXPECTED["incomplete_predictions"],
    }

    report = {
        "status": "RECONCILED" if all(checks.values()) else "UNRESOLVED",
        "expected_reported_totals": EXPECTED,
        "observed_artifacts": {
            "sidecar_rows_stored": len(sidecars),
            "reported_attempts_including_retries": EXPECTED["reported_attempts_including_retries"],
            "attempt_retry_trace_present_in_supplied_files": False,
            "sidecar_unique_prompt_ids": len(set(side_ids)),
            "sidecar_duplicate_prompt_ids": {k: v for k, v in side_counts.items() if v > 1},
            "sidecar_complete_unique_prompts": len(complete_side_ids),
            "sidecar_incomplete_unique_prompts": len(incomplete_side_ids),
            "complete_record_rows": len(records),
            "enriched_record_rows": len(enriched),
            "correct_in_included_complete_records": correct,
            "incorrect_in_included_complete_records": incorrect,
            "included_record_accuracy": (correct / len(records)) if records else None,
            "EI_cache_entries": len(ei_cache_ids),
            "EI_cache_prompt_ids": sorted(set(ei_cache_ids)),
        },
        "prompt_ids": {
            "sidecars": sorted(set(side_ids)),
            "complete_records": sorted(set(record_ids)),
            "enriched_records": sorted(set(enriched_ids)),
            "sidecar_without_complete_record": sorted(complete_side_ids - set(record_ids)),
            "record_without_sidecar": sorted(set(record_ids) - set(side_ids)),
            "incomplete_sidecars": sorted(incomplete_side_ids),
        },
        "checks": checks,
        "interpretation": (
            "The available files do not reproduce the reported 10-prompt/9-complete "
            "pilot totals. The 13 API attempts including retries cannot be verified "
            "because no per-attempt log/manifest is present. A cache entry is not "
            "proof of every API attempt/retry. Obtain the authoritative run "
            "manifest/log and final artifacts from the run owner; do not synthesize rows."
        ) if not all(checks.values()) else "Available files match the reported totals.",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote: {args.output}")
    if report["status"] != "RECONCILED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

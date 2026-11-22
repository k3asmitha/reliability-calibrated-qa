"""
Person A -> Person C handoff file. No API calls.

    python person_a_finqa/export_for_calibration.py data/runs/<prefix>

Writes  <prefix>.calibration.csv   one row per COMPLETE example: the 8 features + label, nothing else
        <prefix>.exclusions.txt    how many examples were excluded and WHY (so the writeup can report it)

Columns: id, is_correct (label), raw_confidence, retrieval_score, retrieval_margin, entity_match, unit_match,
temporal_match, nli_entailment, decision_match.   Booleans are 0/1.

An example is excluded when it is not complete: an error, no confidence (alignment problem such as empty_answer),
no NLI score yet, or no extraction. Excluding is deliberate: the calibrator must never see a made-up confidence.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.pipeline import _read_sidecar  # noqa: E402

FEATURES = ["raw_confidence", "retrieval_score", "retrieval_margin", "entity_match", "unit_match",
            "temporal_match", "nli_entailment", "decision_match"]


def feature_row(rec):
    v = rec.get("verification") or {}
    vals = {"raw_confidence": rec.get("raw_confidence"), "retrieval_score": rec.get("retrieval_score"),
            "retrieval_margin": rec.get("retrieval_margin"), "entity_match": v.get("entity_match"),
            "unit_match": v.get("unit_match"), "temporal_match": v.get("temporal_match"),
            "nli_entailment": v.get("nli_entailment"), "decision_match": v.get("decision_match")}
    if any(x is None for x in vals.values()) or rec.get("is_correct") is None:
        return None
    return {k: (int(x) if isinstance(x, bool) else x) for k, x in vals.items()} | {"is_correct": int(rec["is_correct"])}


def main():
    prefix = sys.argv[1]
    rows = _read_sidecar(Path(f"{prefix}.sidecar.jsonl"))
    kept, why, n_correct = 0, Counter(), 0
    with open(f"{prefix}.calibration.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "is_correct"] + FEATURES)
        w.writeheader()
        for r in rows.values():
            if r.get("status") == "error":
                why["error (API/runtime failure; retry the run)"] += 1
                continue
            fr = feature_row(r["record"]) if r.get("record") and r.get("status") == "complete" else None
            if fr is None:
                for reason in (r.get("incomplete_reasons") or ["incomplete"]):
                    why[reason] += 1
                continue
            w.writerow({"id": r["id"], **fr})
            kept += 1
            n_correct += fr["is_correct"]
    total = len(rows)
    lines = [f"{prefix}", f"examples in run      : {total}",
             f"kept (complete)      : {kept}  ({100 * kept / max(total, 1):.0f}%)",
             f"excluded             : {total - kept}",
             f"kept, accuracy       : {n_correct}/{kept}" + (f" = {100 * n_correct / kept:.0f}%" if kept else ""),
             "exclusion reasons (an example can have several):"]
    lines += [f"  {n:4d}  {reason}" for reason, n in why.most_common()]
    Path(f"{prefix}.exclusions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

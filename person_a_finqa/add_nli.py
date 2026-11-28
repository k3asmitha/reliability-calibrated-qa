"""
Person A. Add NLI entailment scores to an existing run WITHOUT re-running the LLM.

Why a post-pass: pipeline.run_many treats an example that is only missing NLI ('nli_missing') as done, so it will not
revisit it. NLI is deterministic given (cited evidence, answer), so it can be computed afterwards from the sidecar for
free, as soon as Person C's wrapper exists.

    python person_a_finqa/add_nli.py data/runs/<prefix> --nli-module nli.nli_wrapper --nli-func entailment

The function must have the signature   f(premise: str, hypothesis: str) -> float   (probability of entailment, 0..1).
Premise = the evidence blocks the model cited (nli_premise_ids); hypothesis = 'The answer to the question "<q>" is
<answer>.'  Each updated example is appended as a NEW sidecar line (the latest line per id wins), then records.jsonl is
regenerated. Safe to run repeatedly: examples that already have a score are skipped.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.pipeline import _ensure_trailing_newline, _read_sidecar, export_records  # noqa: E402


def build_nli_pair(row):
    """(premise, hypothesis) exactly as the pipeline defines them, or None if there is nothing to check.
    premise    = the evidence blocks the model CITED in its facts (row['nli_premise_ids']), joined by a space
    hypothesis = 'The answer to the question "<question>" is <answer>.'"""
    rec = row.get("record")
    if not rec:
        return None
    by_id = {e["doc_id"]: e["text"] for e in rec.get("evidence", [])}
    premise = " ".join(by_id[i] for i in (row.get("nli_premise_ids") or []) if i in by_id)
    if not premise.strip() or not str(row.get("answer", "")).strip():
        return None
    return premise, f'The answer to the question "{rec["question"]}" is {row.get("answer", "")}.'


def add_nli(out_prefix, nli_fn):
    side_path = Path(f"{out_prefix}.sidecar.jsonl")
    rows = _read_sidecar(side_path)
    _ensure_trailing_newline(side_path)
    updated = skipped_no_premise = 0
    with open(side_path, "a", encoding="utf-8") as f:
        for row in rows.values():
            reasons = list(row.get("incomplete_reasons") or [])
            if row.get("status") == "error" or "nli_missing" not in reasons or not row.get("record"):
                continue
            pair = build_nli_pair(row)
            if pair is None:
                skipped_no_premise += 1
                continue
            score = float(nli_fn(*pair))
            rec = row["record"]
            rec["verification"]["nli_entailment"] = score
            row["verification"]["nli_entailment"] = score
            row["incomplete_reasons"] = [r for r in reasons if r != "nli_missing"]
            row["status"] = "complete" if not row["incomplete_reasons"] else "incomplete"
            row["record"] = rec
            f.write(json.dumps(row, default=str) + "\n")
            updated += 1
    n_records = export_records(out_prefix)
    return {"updated": updated, "skipped_no_premise": skipped_no_premise, "records_now": n_records}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--nli-module", required=True, help="e.g. nli.nli_wrapper")
    ap.add_argument("--nli-func", required=True, help="function(premise, hypothesis) -> float")
    args = ap.parse_args()
    fn = getattr(importlib.import_module(args.nli_module), args.nli_func)
    print(add_nli(args.prefix, fn))


if __name__ == "__main__":
    main()

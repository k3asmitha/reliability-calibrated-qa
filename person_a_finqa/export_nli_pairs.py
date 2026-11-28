"""
Person A -> Person C. Export the EXACT (premise, hypothesis) pairs the pipeline feeds to the NLI model, so NLI models
can be benchmarked on real inputs instead of synthetic ones:

    python person_a_finqa/export_nli_pairs.py data/runs/groq_n35_seed5_k15 --out data/nli_pairs_groq35.jsonl

One JSON object per line:
  id, question, answer, premise, hypothesis, premise_ids, premise_chars, is_correct
`is_correct` is the gold-based LABEL, for offline analysis only (never feed it to the model). The pairs come from
whatever LLM produced the run (Groq here), but their shape and evidence are identical to a Cohere run's.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.add_nli import build_nli_pair  # noqa: E402
from person_a_finqa.pipeline import _read_sidecar  # noqa: E402


def export(prefix, out_path):
    rows = _read_sidecar(Path(f"{prefix}.sidecar.jsonl"))
    n = skipped = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows.values():
            if row.get("status") == "error":
                continue
            pair = build_nli_pair(row)
            if pair is None:
                skipped += 1
                continue
            premise, hypothesis = pair
            f.write(json.dumps({
                "id": row["id"], "question": row["record"]["question"], "answer": row.get("answer"),
                "premise": premise, "hypothesis": hypothesis, "premise_ids": row.get("nli_premise_ids"),
                "premise_chars": len(premise), "is_correct": row.get("is_correct"),
            }) + "\n")
            n += 1
    return n, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n, skipped = export(a.prefix, a.out)
    print(f"wrote {n} pairs to {a.out} (skipped {skipped} with no premise/answer)")

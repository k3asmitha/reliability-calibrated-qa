"""
End-to-end demo of the reliability pipeline (FinQA): question -> evidence -> decision -> verification checklist ->
confidence -> ANSWER / ABSTAIN, using the REAL pipeline outputs and Person C's FROZEN calibrator + threshold.

    python demo/demo.py                         # offline replay: one accepted and one abstained real DEV example
    python demo/demo.py --id "<example id>" --run dev      # replay any example of a finished run (dev/train/test)
    python demo/demo.py --id "<example id>" --live         # run the real pipeline now on a train/dev example
                                                           # (cache hit = free, otherwise 1 Cohere call; never test)
Replay needs no API key. The frozen model is checked against its SHA-256 before use.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from person_a_finqa import apply_frozen as af  # noqa: E402
from person_a_finqa.pipeline import _read_sidecar  # noqa: E402

FEATS = ["raw_confidence", "retrieval_score", "retrieval_margin", "entity_match", "unit_match", "temporal_match",
         "decision_match"]


def features(record):
    v = record.get("verification") or {}
    vals = {"raw_confidence": record.get("raw_confidence"), "retrieval_score": record.get("retrieval_score"),
            "retrieval_margin": record.get("retrieval_margin"), "entity_match": v.get("entity_match"),
            "unit_match": v.get("unit_match"), "temporal_match": v.get("temporal_match"),
            "decision_match": v.get("decision_match")}
    if any(x is None for x in vals.values()):
        return None
    return pd.DataFrame([{k: float(x) for k, x in vals.items()}])


def show(row, meta, model):
    rec, tau = row.get("record"), meta["threshold_selection"]["threshold"]
    print("=" * 78)
    if not rec:
        print(f"{row['id']}\nNo response was obtained ({row.get('error', 'error')[:80]}).\nFINAL: ABSTAIN (no usable answer)")
        return
    print(f"QUESTION: {rec['question']}\n  (example {row['id']})\n")
    cited = set(row.get("nli_premise_ids") or [])
    print("EVIDENCE (blocks the model cited; top-ranked first):")
    ev = [e for e in rec["evidence"] if e["doc_id"] in cited] or rec["evidence"][:2]
    for e in ev[:4]:
        print(f"  [{e['doc_id']}] {e['text'][:170]}")
    print(f"  retrieval_score={rec['retrieval_score']:.2f}  margin={rec['retrieval_margin']:.2f}")
    print(f"\nDECISION: program = {row.get('program')}\n          model answer = {row.get('answer')!r}")
    v = rec.get("verification") or {}
    print("\nVERIFICATION CHECKLIST:")
    for k in ("entity_match", "unit_match", "temporal_match", "decision_match"):
        print(f"  [{'x' if v.get(k) else ' '}] {k}")
    if row.get("decision_failure"):
        print(f"      decision check failed because: {row['decision_failure']}")
    X = features(rec)
    print(f"\nRAW CONFIDENCE (mean answer-token probability): {rec.get('raw_confidence')}")
    if X is None:
        print(f"FINAL: ABSTAIN (no usable answer: {row.get('incomplete_reasons') or row.get('alignment_reason')})")
        return
    p = float(af.score(meta, model, X)[0])
    print(f"CALIBRATED P(correct) = {p:.3f}   frozen threshold = {tau:.3f}")
    print(f"FINAL: {'ANSWER -> ' + str(row['answer']) if p >= tau else 'ABSTAIN (confidence below threshold)'}")
    print(f"(for reference only, the gold answer is {rec.get('gold_answer')}; correct={rec.get('is_correct')})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id")
    ap.add_argument("--run", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    meta, model = af.load_frozen()
    tau = meta["threshold_selection"]["threshold"]
    if a.live:
        if not a.id:
            sys.exit("--live needs --id")
        from person_a_finqa import pipeline as pl
        from person_a_finqa.run_pipeline import make_llm_fn
        ex = next((e for s in ("dev", "train") for e in json.load(open(ROOT / "data/finqa" / f"{s}.json"))
                   if e["id"] == a.id), None)
        if ex is None:
            sys.exit("id not found in train/dev (the test split is not available to --live)")
        rec, side = pl.run_example(ex, make_llm_fn("cohere", None), k=15, tokenizer="regex")
        show({**side, "record": rec}, meta, model)
        return
    prefix = ROOT / "data" / "runs" / f"cohere_{a.run}_n400_seed13_k15"
    rows = _read_sidecar(Path(f"{prefix}.sidecar.jsonl"))
    if a.id:
        if a.id not in rows:
            sys.exit(f"{a.id} is not in {prefix.name}")
        show(rows[a.id], meta, model)
        return
    picks = {"accepted": None, "abstained": None}
    for r in rows.values():                                  # first real example of each kind
        X = features(r["record"]) if r.get("record") else None
        if X is None:
            continue
        kind = "accepted" if float(af.score(meta, model, X)[0]) >= tau else "abstained"
        picks[kind] = picks[kind] or r
        if all(picks.values()):
            break
    for r in picks.values():
        if r:
            show(r, meta, model)


if __name__ == "__main__":
    main()

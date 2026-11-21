"""
Person A. Analyse a pipeline run (no API calls):

    python person_a_finqa/analyze_run.py data/runs/groq_n35_seed5_k15

Answers the questions a calibrator will eventually ask of these features:
  * does each feature separate correct from incorrect answers?  (rate when true/false, AUROC, point-biserial r)
  * how much of the 'wrong' is label noise (the human answer disagrees with the scored gold)?
  * what do the failures of each check actually look like? (declared unit / time / value next to the cited block)

AUROC = probability that a randomly chosen CORRECT example scores higher than a randomly chosen INCORRECT one
(0.5 = no signal, ties count half). With few examples these numbers are noise: the script says so.
"""
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.pipeline import _read_sidecar  # noqa: E402
from person_a_finqa.verification_v2 import unit_cues  # noqa: E402

BINARY = ("entity_match", "unit_match", "temporal_match", "decision_match")
MIN_N = 30


# ---------------------------------------------------------------- pure statistics (unit-tested)
def auroc(scores, labels):
    """Mann-Whitney AUROC for label==True as the positive class. None if a class is empty."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def point_biserial(scores, labels):
    n = len(scores)
    if n < 3:
        return None
    y = [1.0 if l else 0.0 for l in labels]
    mx, my = sum(scores) / n, sum(y) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in scores))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (v - my) for x, v in zip(scores, y)) / (sx * sy)


def rate(rows):
    return f"{sum(r['is_correct'] for r in rows)}/{len(rows)} correct" + \
           (f" ({100 * sum(r['is_correct'] for r in rows) / len(rows):.0f}%)" if rows else "")


def fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


# ---------------------------------------------------------------- loading
def load_rows(prefix):
    rows = []
    for row in _read_sidecar(Path(f"{prefix}.sidecar.jsonl")).values():
        if row.get("status") == "error" or "is_correct" not in row:
            continue
        rec = row.get("record") or {}
        row = dict(row)
        row["retrieval_score"] = rec.get("retrieval_score")
        row["retrieval_margin"] = rec.get("retrieval_margin")
        row["gold_answer"] = rec.get("gold_answer")
        row["evidence_by_id"] = {e["doc_id"]: e["text"] for e in rec.get("evidence", [])}
        rows.append(row)
    return rows


# ---------------------------------------------------------------- report
def report(prefix):
    rows = load_rows(prefix)
    n = len(rows)
    if not n:
        print("no completed/incomplete examples found (all errors?)")
        return
    print(f"examples analysed: {n} | {rate(rows)}")
    if n < MIN_N:
        print(f"!! n < {MIN_N}: every number below is a DEBUGGING signal, not a finding.")

    print("\n-- label noise: does FinQA's human answer agree with the scored gold? --")
    for flag, name in ((True, "human answer AGREES"), (False, "human answer DISAGREES"), (None, "no human answer")):
        sub = [r for r in rows if r.get("human_answer_agrees") is flag]
        if sub:
            print(f"  {name:24s} {rate(sub)}")

    print("\n-- binary verification features --")
    for key in BINARY:
        t = [r for r in rows if r["verification"].get(key)]
        f = [r for r in rows if not r["verification"].get(key)]
        a = auroc([1.0 if r["verification"].get(key) else 0.0 for r in rows], [r["is_correct"] for r in rows])
        print(f"  {key:15s} true: {rate(t):26s} false: {rate(f):26s} AUROC {fmt(a)}")
    print("\n-- how many of the four checks pass --")
    for c in (4, 3, 2, 1, 0):
        sub = [r for r in rows if sum(bool(r["verification"].get(k)) for k in BINARY) == c]
        if sub:
            print(f"  {c} pass: {rate(sub)}")

    print("\n-- continuous features (rows where present) --")
    for name, getter in (("retrieval_score", lambda r: r["retrieval_score"]),
                         ("retrieval_margin", lambda r: r["retrieval_margin"]),
                         ("raw_confidence", lambda r: r.get("raw_confidence")),
                         ("nli_entailment", lambda r: r["verification"].get("nli_entailment"))):
        pairs = [(getter(r), r["is_correct"]) for r in rows if getter(r) is not None]
        if len(pairs) < 3:
            print(f"  {name:18s} too few values ({len(pairs)})")
            continue
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        print(f"  {name:18s} n={len(pairs):4d}  AUROC {fmt(auroc(xs, ys))}  point-biserial r {fmt(point_biserial(xs, ys))}")

    print("\n-- verified but WRONG (all four checks pass, is_correct False) --")
    shown = 0
    for r in rows:
        if all(r["verification"].get(k) for k in BINARY) and not r["is_correct"]:
            print(f"  {r['id']}: answer={str(r.get('answer'))[:22]!r} gold={r.get('gold_answer')!r} "
                  f"human_agrees={r.get('human_answer_agrees')}")
            shown += 1
    if not shown:
        print("  none")

    print("\n-- concrete failures of each check (declared values next to the cited block) --")
    samples = {"entity": [], "unit": [], "time": []}
    for r in rows:
        for f in (r.get("verification_diagnostics") or {}).get("facts", []):
            blk = r["evidence_by_id"].get(f.get("source_id"), "")
            if not f.get("cited_block_found"):
                samples["entity"].append((r["id"], f"cited id {f.get('source_id')!r} is not among the shown blocks"))
            elif not (f.get("entity_ok") and f.get("value_ok")):
                why = "value not found" if not f.get("value_ok") else "entity words not found"
                if f.get("value_magnitude_only"):
                    why = "value found only with the OPPOSITE sign"
                samples["entity"].append((r["id"], f"{why}: entity={f.get('entity')!r} value={f.get('value')!r} | "
                                                   f"block={blk[:110]!r}"))
            if f.get("cited_block_found") and not f.get("unit_ok"):
                samples["unit"].append((r["id"], f"declared unit={f.get('unit')!r} needs {sorted(unit_cues(f.get('unit') or ''))}"
                                                 f" but block has {sorted(unit_cues(blk))} | block={blk[:90]!r}"))
            if f.get("cited_block_found") and not f.get("time_ok"):
                samples["time"].append((r["id"], f"declared time={f.get('time')!r} | block={blk[:110]!r}"))
    for k, items in samples.items():
        print(f"  [{k}] {len(items)} failing facts; first 5:")
        for rid, text in items[:5]:
            print(f"    {rid}: {text}")

    reasons = Counter(x for r in rows for x in r.get("incomplete_reasons", []))
    print(f"\nincomplete reasons: {dict(reasons)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python person_a_finqa/analyze_run.py data/runs/<prefix>   (no .sidecar.jsonl suffix)")
    report(sys.argv[1])

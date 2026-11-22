"""
Person A. Automatic FIRST-PASS error taxonomy for every INCORRECT example (no API calls):

    python person_a_finqa/error_taxonomy.py data/runs/<prefix>        # prints counts, writes <prefix>.errors.csv

Each wrong answer gets ONE primary category by the first rule that fires (order = most specific cause first):
  label_noise_suspect      FinQA's human answer disagrees with the scored gold (not the model's fault)
  extraction_error         no usable JSON / empty or unparseable answer / confidence withheld by alignment
  near_miss_rounding       answer is a number within 0.5% of the gold (official exact-match after 5-decimal rounding
                           still marks it wrong; usually the gold was rounded to fewer digits)
  malformed_program        program has a forward '#n', wrong arity, or no program
  table_row_hallucinated   table op names a row that is not in the table
  arithmetic_slip          program is valid but the written answer disagrees with it
  evidence_error           gold evidence not all in the retrieved top-k (retrieval_all_gold False)
  entity_unit_time_error   a grounding check (entity/unit/temporal) failed
  wrong_operation          program valid, answer consistent with it, evidence retrieved, grounded: still wrong
This is a draft for you to confirm by hand (the CSV has question/program/answer/gold side by side); keep the
CSV's `manual_category` column for the hand-coded label used in the inter-rater check with Person B.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.pipeline import _read_sidecar  # noqa: E402


def _num(x):
    try:
        return float(str(x).replace(",", "").replace("%", "").strip())
    except ValueError:
        return None


def near_miss(answer, gold, rel=0.005):
    a, g = _num(answer), _num(gold)
    if a is None or g is None or a == g:
        return False
    return abs(a - g) <= rel * max(abs(g), 1e-12)


def categorize(row):
    """Primary error category for an incorrect, non-error sidecar row."""
    if row.get("human_answer_agrees") is False:
        return "label_noise_suspect"
    reasons = row.get("incomplete_reasons") or []
    align = str(row.get("alignment_reason") or "")
    ans = str(row.get("answer") or "").strip()
    fail = str(row.get("decision_failure") or "")
    if (align and align not in ("partial_coverage",)) or not ans or "no_facts" in reasons \
            or fail in ("answer_unparsed", "answer_has_ellipsis", "answer_is_step_reference"):
        return "extraction_error"
    if near_miss(ans, (row.get("record") or {}).get("gold_answer")):
        return "near_miss_rounding"
    if fail.startswith(("forward_reference", "wrong_arity", "no_program", "not_a_call_list", "program_not_normalizable")):
        return "malformed_program"
    if fail == "table_row_not_found_or_invalid_step":
        return "table_row_hallucinated"
    if fail == "answer_disagrees_with_program":
        return "arithmetic_slip"
    if row.get("retrieval_all_gold_in_evidence") is False:
        return "evidence_error"
    v = row.get("verification") or {}
    if not (v.get("entity_match") and v.get("unit_match") and v.get("temporal_match")):
        return "entity_unit_time_error"
    return "wrong_operation"


def main():
    prefix = sys.argv[1]
    rows = [r for r in _read_sidecar(f"{prefix}.sidecar.jsonl").values() if r.get("status") != "error"]
    wrong = [r for r in rows if not r.get("is_correct")]
    cats = Counter()
    out = Path(f"{prefix}.errors.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "auto_category", "manual_category", "question", "program", "answer", "gold",
                    "decision_failure", "alignment_reason"])
        for r in wrong:
            c = categorize(r)
            cats[c] += 1
            rec = r.get("record") or {}
            w.writerow([r["id"], c, "", rec.get("question"), r.get("program"), r.get("answer"),
                        rec.get("gold_answer"), r.get("decision_failure"), r.get("alignment_reason")])
    print(f"{len(rows)} examples (non-error), {len(wrong)} incorrect ({100 * len(wrong) / max(len(rows), 1):.0f}%)")
    for c, n in cats.most_common():
        print(f"  {c:24s} {n:4d}  ({100 * n / max(len(wrong), 1):.0f}% of errors)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

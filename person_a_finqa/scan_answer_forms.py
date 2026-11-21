"""
Person A. Run on train.json (no API calls, free):   python person_a_finqa/scan_answer_forms.py

Question 1: how does FinQA's human-written qa.answer relate to the scored gold qa.exe_ans?
  (decides how is_correct, the calibrator's training label, must be computed)
Question 2: what SIGN convention do questions with 'decrease' / 'increase' / 'change' wording use?
  (decides whether the extraction prompt may safely say anything about signs)

v2: the old 'other_mismatch' bucket (742 of 6,251 on the real data) is split into
  sign_differs_only | off_by_rounding_or_truncation | sign_differs_plus_rounding | genuine_disagreement
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data" / "finqa" / "train.json"
DEC_WORDS = ("decrease", "decline", "reduction", "reduced", "drop", "fell", "decreased")
INC_WORDS = ("increase", "growth", "grew", "rise", "rose", "gain")


def first_number(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", s.replace("\u2212", "-"))
    return float(m.group(0).replace(",", "")) if m else None


def classify(ans, gold):
    """Returns a category name for a numeric gold; see module docstring."""
    n = first_number(str(ans))
    if n is None:
        return "answer_not_numeric"
    pct = "%" in str(ans)
    m = re.search(r"\.(\d+)", str(ans).replace(",", ""))
    d = len(m.group(1)) if m else 0
    g = float(gold)
    if pct and round(g * 100, d) == round(n, d):
        return "pct_answer__gold_decimal"
    if pct and round(g, d) == round(n, d):
        return "pct_answer__gold_percent_number"
    if (not pct) and round(g, d) == round(n, d):
        return "bare_answer__gold_same"
    if (not pct) and round(g * 100, d) == round(n, d):
        return "bare_answer__gold_is_decimal_of_it"
    scales = [g * 100, g] if pct else [g, g * 100]
    tol = 1.5 * 10 ** (-d)
    if any(round(abs(sc), d) == round(abs(n), d) for sc in scales):
        return "mismatch: sign_differs_only"
    if any(abs(sc - n) <= tol for sc in scales):
        return "mismatch: off_by_rounding_or_truncation"
    if any(abs(abs(sc) - abs(n)) <= tol for sc in scales):
        return "mismatch: sign_differs_plus_rounding"
    return "mismatch: genuine_disagreement"


def sign_group(question):
    q = question.lower()
    dec, inc = any(w in q for w in DEC_WORDS), any(w in q for w in INC_WORDS)
    if dec and inc:
        return "both increase+decrease words"
    if dec:
        return "decrease words only"
    if inc:
        return "increase words only"
    if "change" in q:
        return "'change' only"
    return "none of those words"


def main():
    data = json.load(open(DATA_PATH, encoding="utf-8"))
    kinds, examples = Counter(), defaultdict(list)
    signs = defaultdict(lambda: Counter())
    for ex in data:
        qa = ex["qa"]
        ans, gold = qa.get("answer"), qa["exe_ans"]
        if isinstance(gold, str):
            kinds["gold_yes_no"] += 1
            continue
        g = float(gold)
        signs[sign_group(qa["question"])]["negative" if g < 0 else ("zero" if g == 0 else "positive")] += 1
        if ans is None:
            kinds["no_answer_field"] += 1
            continue
        k = classify(ans, gold)
        kinds[k] += 1
        if k.startswith("mismatch") and len(examples[k]) < 4:
            examples[k].append((ex["id"], ans, gold, qa["program"]))

    total = len(data)
    print(f"examples: {total}")
    print("\n-- relation between qa.answer (human) and qa.exe_ans (scored) --")
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {k:44s} {v:5d}  ({100*v/total:.1f}%)")
    for k, rows in examples.items():
        print(f"\n  examples of '{k}':")
        for r in rows:
            print("    ", r)

    print("\n-- sign of gold exe_ans by question wording (numeric golds only) --")
    for grp, c in sorted(signs.items(), key=lambda kv: -sum(kv[1].values())):
        t = sum(c.values())
        print(f"  {grp:30s} n={t:5d}  negative {c['negative']:5d} ({100*c['negative']/t:4.1f}%)  "
              f"positive {c['positive']:5d} ({100*c['positive']/t:4.1f}%)  zero {c['zero']}")
    print("\nREAD THIS BEFORE EDITING THE PROMPT: if 'decrease words only' golds are mostly positive,")
    print("telling the model to always report a negative number for decreases would break those.")


if __name__ == "__main__":
    if not DATA_PATH.exists():
        sys.exit(f"missing {DATA_PATH}")
    main()

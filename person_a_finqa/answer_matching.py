"""
Person A. Turns a free-text LLM answer into numeric/categorical form and compares
it with FinQA's gold `exe_ans`. This produces `verification.decision_match` and
`is_correct` for the schema — and is_correct is the TRAINING LABEL for the
calibrator, so a systematic bug here silently corrupts the whole project.

Why this isn't a one-line "% -> /100": FinQA's gold exe_ans is the output of a DSL
program, so its scale depends on the program. A growth rate comes out as a decimal
(0.10134) but a program that ends in multiply(#0, const_100) comes out as a percent
number (e.g. 14.1). The model's text answer "14.1%" can therefore correspond to
EITHER 0.141 or 14.1. We try every plausible representation and record WHICH one
matched (`how`), so you can report strict vs. lenient accuracy later and check
that the lenient path isn't doing suspicious work.

(Run person_a_finqa/scan_answer_forms.py on train.json to see the real split of
conventions in the data before trusting any of this.)

This is "official-style" matching: the official evaluator's round-to-5 exact
equality, applied to OUR normalization of free text. See docs/null_resolution_log.md row 5.
"""
import re

_YESNO = {"yes": "yes", "no": "no", "true": "yes", "false": "no"}
_SCALE_WORDS = re.compile(r"(?i)\b(thousand|million|billion|trillion)s?\b")
_NOISE_WORDS = re.compile(r"(?i)\b(percent|percentage|usd|us|dollars?)\b")


def parse_answer(raw) -> dict:
    """
    Returns {"kind": "yesno"|"number"|"unparsed", "value", "is_percent", "scale_word"}.
    Scale words (million/billion) are stripped but REPORTED: FinQA gold values are in
    the document's own units (a "$407 million" answer has gold 407.0), so the bare
    number is what we compare — but the stripped word is kept for the audit log.
    """
    s = "" if raw is None else str(raw).strip()
    out = {"kind": "unparsed", "value": None, "is_percent": False, "scale_word": None}
    if not s:
        return out

    low = s.lower().strip(" .!\"'")
    if low in _YESNO:
        return {**out, "kind": "yesno", "value": _YESNO[low]}

    t = s.replace("\u2212", "-").replace("\u2013", "-")  # unicode minus / en dash
    negative = False
    if t.startswith("(") and t.endswith(")"):  # accounting-style negative
        negative, t = True, t[1:-1]

    out["is_percent"] = ("%" in t) or bool(re.search(r"(?i)\bpercent", t))
    m = _SCALE_WORDS.search(t)
    if m:
        out["scale_word"] = m.group(1).lower()
    t = _SCALE_WORDS.sub("", t)
    t = _NOISE_WORDS.sub("", t)
    t = t.replace("%", "").replace("$", "").replace(",", "").replace(" ", "")
    try:
        val = float(t)
    except ValueError:
        return out
    if negative:
        val = -abs(val)
    return {**out, "kind": "number", "value": val}


def candidate_values(parsed: dict):
    """Ordered (label, value) pairs of plausible numeric readings of the answer."""
    x = parsed["value"]
    if parsed["is_percent"]:
        return [("percent_as_decimal", x / 100.0), ("as_written", x)]
    return [("as_written", x), ("bare_percent_as_decimal", x / 100.0), ("decimal_as_percent", x * 100.0)]


def match_gold(raw_answer, gold_exe_ans) -> dict:
    """
    Compare a free-text answer with gold exe_ans (float, or "yes"/"no").
    Numeric comparison = round(candidate, 5) == gold (gold untouched), the official rule.
    Returns {"match": bool, "how": label|None, "parsed": ...}.
    """
    parsed = parse_answer(raw_answer)
    if parsed["kind"] == "unparsed":
        return {"match": False, "how": "unparsed", "parsed": parsed}

    if isinstance(gold_exe_ans, str):
        g = gold_exe_ans.strip().lower()
        ok = parsed["kind"] == "yesno" and parsed["value"] == g
        return {"match": ok, "how": "yesno" if ok else None, "parsed": parsed}

    if parsed["kind"] == "yesno":
        return {"match": False, "how": None, "parsed": parsed}

    # Official contract (code/evaluate.py): predicted result is round(x, 5); it is then
    # compared with `==` against the STORED gold value, which is NOT rounded again.
    # Gold is deliberately left untouched here too. (Every train gold value is already a
    # 5-decimal number: all 6,251 gold programs re-execute to exactly their exe_ans.)
    gold = float(gold_exe_ans)
    for label, val in candidate_values(parsed):
        if round(val, 5) == gold:
            return {"match": True, "how": label, "parsed": parsed}
    return {"match": False, "how": None, "parsed": parsed}

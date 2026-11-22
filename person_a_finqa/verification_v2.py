"""
Person A. Verification features for schema_v2's `verification` block, computed WITHOUT gold.

WHY GOLD-FREE: these fields are calibrator input features. Anything computed against the gold answer or gold
evidence would leak `is_correct` into the features: the calibrator would look near-perfect on train/dev/test and
be useless on a real question. Gold is used in exactly one place, is_correct (answer_matching.match_gold).

WHAT EACH CHECK ACTUALLY DOES (heuristics, v2 -- they verify less than their names might suggest):
  entity_match   : every fact cites an evidence block that (a) contains most of the entity's words and (b) contains
                   the fact's SIGNED value. It does not check that the entity is the RIGHT one for the question.
  unit_match     : every declared unit cue (%, $, thousand/million/billion) appears in the cited block.
  temporal_match : every year/period the fact declares appears in the cited block, OR (when the cited block is a
                   table row) anywhere in the evidence shown to the model. FinQA table-row blocks carry no year of
                   their own ('the change in period of ... is 538'); the period lives in sibling rows ('balance as
                   of september 29 2006'), the caption, or a surrounding text sentence ('as of december 31, 2010').
                   Consequence: for table facts this check only fails when the year is absent from ALL evidence. Blank time = not applicable.
  decision_match : the model's own program (after canonical re-spacing) executes under FinQA's evaluator, every
                   numeric literal in it is one of the extracted fact values, and the stated answer agrees with the
                   program's result (1% relative tolerance, the doc's placeholder). It checks INTERNAL consistency;
                   a consistent program built on a wrong-but-grounded fact still passes.

SIGN HANDLING (value_supported): signs are matched against the cited text. Recognised negatives: an adjacent
minus ('-25', '$-25') and accounting parentheses ('( 25 )', '$ ( 25 )'). NOT treated as negative: a spaced hyphen
(ranges like '2006 - 2007'), a hyphen after a letter/digit ('5-15'), duplicated parentheticals ('13 ( 13 )',
'23.6% ( 23.6 % )'), and parenthesised years. Known limit: if the text says 'decrease of 25' (no sign) and the model
records -25, the fact FAILS by design; such cases are counted separately as `value_magnitude_only` in the
diagnostics so their frequency can be measured.
"""
import importlib.util
import math
import re
import sys
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.answer_matching import parse_answer, candidate_values  # noqa: E402

_OFFICIAL = None
_STOP = {"the", "of", "and", "in", "for", "to", "a", "an", "on", "at", "by", "from", "as", "is", "was", "its"}
_NA_TIME = {"", "n/a", "na", "none", "null", "-"}
# DSL constants that may legitimately appear as const_<n> WITHOUT being an extracted fact. Taken from the 6,251 gold
# programs (scan_dsl_constants.py, 2026-11-21): these 17 are the only constants the dataset uses.
SAFE_CONSTS = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "100", "1000", "10000", "100000", "1000000",
               "1000000000", "m1"}
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _official():
    """Load the vendored FinQA evaluator by file path (avoids clashing with the HF `evaluate` package)."""
    global _OFFICIAL
    if _OFFICIAL is None:
        if "tqdm" not in sys.modules:
            try:
                import tqdm  # noqa: F401
            except ImportError:           # evaluate.py imports tqdm but only its CLI driver uses it
                stub = ModuleType("tqdm")
                stub.tqdm = lambda x=None, *a, **k: x
                sys.modules["tqdm"] = stub
        path = Path(__file__).resolve().parent.parent / "reference" / "finqa_official" / "evaluate.py"
        spec = importlib.util.spec_from_file_location("finqa_official_evaluate", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _OFFICIAL = mod
    return _OFFICIAL


# ---------------------------------------------------------------- numbers and signs
def coerce_number(v):
    """float for int/float; parses numeric strings ('1,234', '$5.2', '12.5%', '(5.2)', '-3'); else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace("\u2212", "-")
        neg = s.startswith("(") and s.endswith(")")
        s = s.strip("()").replace("$", "").replace(",", "").replace("%", "").strip()
        try:
            x = float(s)
        except ValueError:
            return None
        return -abs(x) if neg else x
    return None


def signed_numbers_in(text):
    """Every number in `text` with its sign as written (see module docstring for the rules)."""
    out = []
    for m in _NUM_RE.finditer(text):
        s, e = m.span()
        try:
            x = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        neg = False
        if s > 0 and text[s - 1] in "-\u2212" and (s == 1 or not text[s - 2].isalnum()):
            neg = True
        else:
            before = text[:s].rstrip()
            if before.endswith("$"):
                before = before[:-1].rstrip()
            after = text[e:].lstrip()
            if before.endswith("(") and after.startswith(")"):
                prev = before[:-1].rstrip()
                is_year = "." not in m.group(0) and 1900 <= x <= 2100
                if not (prev.endswith("%") or (prev and prev[-1].isdigit())) and not is_year:
                    neg = True
        out.append(-x if neg else x)
    return out


def numbers_in(text):
    """Unsigned magnitudes (kept for compatibility)."""
    return [abs(x) for x in signed_numbers_in(text)]


def value_supported(value, text):
    """SIGNED match of the fact's value against the cited block."""
    x = coerce_number(value)
    return x is not None and any(math.isclose(x, n, rel_tol=1e-9, abs_tol=1e-9) for n in signed_numbers_in(text))


def value_magnitude_supported(value, text):
    x = coerce_number(value)
    return x is not None and any(math.isclose(abs(x), abs(n), rel_tol=1e-9, abs_tol=1e-9)
                                 for n in signed_numbers_in(text))


# ---------------------------------------------------------------- entity / unit / time
def _stem(t):
    return t[:-1] if t.endswith("s") and len(t) > 3 else t


def content_tokens(s):
    return [_stem(t) for t in re.findall(r"[a-z]+", str(s).lower()) if t not in _STOP and len(t) > 1]


def entity_supported(entity, text, min_frac=0.6):
    toks = content_tokens(entity)
    if not toks:
        return False
    src = {_stem(t) for t in re.findall(r"[a-z]+", text.lower())}
    if sum(t in src for t in toks) / len(toks) >= min_frac:
        return True
    # FinQA source text sometimes fuses words ('europeancruiseguests'): fall back to the whole entity, spaces
    # removed, appearing inside the block with spaces removed (strict: ALL tokens, in order).
    squashed = re.sub(r"[^a-z]", "", text.lower())
    joined = "".join(t for t in re.findall(r"[a-z]+", str(entity).lower()) if t not in _STOP and len(t) > 1)
    return len(joined) >= 8 and (joined in squashed or joined.rstrip("s") in squashed)


def unit_cues(s):
    s = str(s).lower()
    cues = set()
    if "%" in s or "percent" in s:
        cues.add("percent")
    if "$" in s or "usd" in s or "dollar" in s:
        cues.add("usd")
    for w in ("thousand", "million", "billion"):
        if w in s:
            cues.add(w)
    return cues


_SCALE = {"thousand", "million", "billion"}


def unit_supported(unit, text, context_text=None):
    """
    %, $ cues must appear in the CITED block (they are properties of that number's own formatting). A SCALE word
    (thousand/million/billion) may appear in the cited block OR anywhere in the evidence the model was shown
    (context_text), because tables state their scale once, in a caption or the surrounding text, not in every row.
    Found on the first real panel: 'unit_match' separated nothing, partly for this reason.
    """
    declared, available = unit_cues(unit), unit_cues(text)
    scales_anywhere = (available | (unit_cues(context_text) if context_text else set())) & _SCALE
    if "usd" in declared and "usd" not in available and scales_anywhere:
        declared = declared - {"usd"}      # a '( in millions )' caption implies currency; cells carry no '$'
    return (declared - _SCALE) <= available and (declared & _SCALE) <= scales_anywhere


def temporal_supported(time, text):
    t = str(time or "").strip().lower()
    if t in _NA_TIME:
        return True                        # nothing to verify (counted in diagnostics)
    years = re.findall(r"(?:19|20)\d{2}", t)
    if years:
        return all(y in text for y in years)  # substring on purpose: headers like 'dec 282013' occur
    toks = content_tokens(t)
    src = {_stem(x) for x in re.findall(r"[a-z]+", text.lower())}
    return bool(toks) and all(x in src for x in toks)


def _clean_id(source_id):
    return str(source_id or "").strip().strip("[]").strip()


def check_facts(facts, evidence_by_id):
    per_fact = []
    all_text = " ".join(evidence_by_id.values())
    for f in facts or []:
        sid = _clean_id(f.get("source_id"))
        if sid.lower().startswith("const"):
            continue                        # a DSL constant listed as a "fact": not evidence, not checked
        text = evidence_by_id.get(sid)
        na = str(f.get("time", "")).strip().lower() in _NA_TIME
        if text is None:
            per_fact.append({"source_id": sid, "cited_block_found": False, "entity_ok": False, "value_ok": False,
                             "value_magnitude_only": False, "unit_ok": False, "time_ok": False, "time_na": na,
                             "entity": f.get("entity"), "value": f.get("value"), "unit": f.get("unit"),
                             "time": f.get("time")})
            continue
        value_ok = value_supported(f.get("value"), text)
        time_in_block = temporal_supported(f.get("time", ""), text)
        time_in_table = (not time_in_block and sid.startswith("table_")
                         and temporal_supported(f.get("time", ""), all_text))
        per_fact.append({
            "source_id": sid, "cited_block_found": True,
            "entity_ok": entity_supported(f.get("entity", ""), text),
            "value_ok": value_ok,
            "value_magnitude_only": (not value_ok) and value_magnitude_supported(f.get("value"), text),
            "unit_ok": unit_supported(f.get("unit", ""), text, all_text),
            "time_ok": time_in_block or time_in_table,
            "time_via_table_context": bool(time_in_table),
            "time_na": na,
            "entity": f.get("entity"), "value": f.get("value"), "unit": f.get("unit"), "time": f.get("time"),
        })
    has = bool(per_fact)
    return {
        "entity_match": has and all(p["entity_ok"] and p["value_ok"] for p in per_fact),
        "unit_match": has and all(p["unit_ok"] for p in per_fact),
        "temporal_match": has and all(p["time_ok"] for p in per_fact),
        "per_fact": per_fact,
    }


# ---------------------------------------------------------------- programs
_STEP = re.compile(r"\s*([a-z_]+)\s*\(([^()]*)\)\s*(?:,|$)")


_OPS = {"add", "subtract", "multiply", "divide", "exp", "greater", "table_max", "table_min", "table_sum",
        "table_average"}


def _split_top(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            parts.append(cur.strip()); cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    parts.append(cur.strip())
    return parts


def flatten_nested(program):
    """
    'divide(subtract(645, 713), 713)' -> 'subtract(645, 713), divide(#0, 713)'. A purely syntactic, meaning-preserving
    rewrite (post-order) of nested calls into FinQA's flat step list. Returns None if it is not a clean nested
    expression. The prompt forbids nesting, so callers record that nesting happened (see decision diagnostics).
    """
    steps = []

    def parse(expr):
        m = re.fullmatch(r"([a-z_]+)\((.*)\)", expr.strip(), flags=re.S)
        if not m or m.group(1) not in _OPS:
            return expr.strip()                                   # plain atom
        args = [parse(a) for a in _split_top(m.group(2))]
        if m.group(1).startswith("table") and len(args) == 1:
            args.append("none")
        if len(args) != 2 or "" in args:
            raise ValueError("arity")
        steps.append(f"{m.group(1)}({args[0]}, {args[1]})")
        return f"#{len(steps) - 1}"

    try:
        top = _split_top((program or "").strip())
        for t in top:
            parse(t)
    except ValueError:
        return None
    return ", ".join(steps) if steps else None


def normalize_program(program):
    """
    Canonical 'op(a, b), op(#0, c)' form, or None if the text is not a flat list of two-argument steps.
    The official tokenizer needs exactly ', ' separators, so logically valid programs written as 'op(a,b),op(c,d)'
    were being rejected. One-argument table ops get ', none' appended. Nested calls are rejected (not valid DSL).
    """
    s = (program or "").strip()
    if not s:
        return None
    steps, pos = [], 0
    while pos < len(s):
        m = _STEP.match(s, pos)
        if not m:
            return flatten_nested(s)
        op, args = m.group(1), [a.strip() for a in m.group(2).split(",")]
        if op.startswith("table") and len(args) == 1:
            args.append("none")
        if len(args) != 2 or any(a == "" for a in args):
            return None
        steps.append(f"{op}({args[0]}, {args[1]})")
        pos = m.end()
    return ", ".join(steps) if steps else None


def program_literals(program):
    """
    Numeric literals that must be grounded in the facts: plain numbers AND const_<n> where n is not one of the standard
    DSL constants (a model writing 'const_67.2' for an ordinary number must not slip past grounding).
    #n references and table-op arguments are skipped. A None entry = unparseable argument.
    """
    lits = []
    for op, args in re.findall(r"([a-z_]+)\(([^)]*)\)", program or ""):
        if op.startswith("table"):
            continue
        for a in (x.strip() for x in args.split(",")):
            if not a or a.startswith("#"):
                continue
            if a.startswith("const_"):
                name = a[len("const_"):]
                if name in SAFE_CONSTS:
                    continue
                lits.append(float(name) if re.fullmatch(r"-?\d+(?:\.\d+)?", name) else None)
                continue
            m = re.search(r"-?\d[\d,]*(?:\.\d+)?", a)
            lits.append(float(m.group(0).replace(",", "")) if m else None)
    return lits


_REF = re.compile(r"#(\d+)")


def program_failure_reason(program):
    """WHY a program text is not a valid flat DSL program (None if it looks structurally fine). Diagnostic only:
    it answers 'was decision_match False because the model's procedure was malformed, or because our check was
    too strict?'"""
    s = (program or "").strip()
    if not s:
        return "no_program"
    if re.search(r"\([^()]*\(", s):
        return "nested_call"
    steps = re.findall(r"([a-z_]+)\s*\(([^()]*)\)", s)
    if not steps:
        return "not_a_call_list"
    for idx, (op, args) in enumerate(steps):
        parts = [a.strip() for a in args.split(",")]
        if op.startswith("table") and len(parts) == 1:
            parts.append("none")
        if len(parts) != 2 or "" in parts:
            return f"wrong_arity:{op}({len(parts)} args)"
        for a in parts:
            m = _REF.fullmatch(a)
            if m and int(m.group(1)) >= idx:
                return f"forward_reference:{a}_in_step_{idx}"
    return None


def answer_failure_reason(answer):
    a = str(answer or "").strip()
    if re.fullmatch(r"#\d+", a):
        return "answer_is_step_reference"
    if "..." in a or "\u2026" in a:
        return "answer_has_ellipsis"
    if parse_answer(a)["kind"] == "unparsed":
        return "answer_unparsed"
    return None


def decision_consistency(program, answer, facts, table, rel_tol=5e-4):
    diag = {"program_valid": False, "normalized_program": None, "executed": None,
            "operands_grounded": False, "answer_consistent": False, "failure": None}
    norm = normalize_program(program)
    diag["normalized_program"] = norm
    if norm is None:
        diag["failure"] = program_failure_reason(program) or "program_not_normalizable"
        return False, diag
    off = _official()
    try:
        invalid, result = off.eval_program(off.program_tokenization(norm), table)
    except Exception:
        diag["failure"] = program_failure_reason(program) or "execution_error"
        return False, diag
    if invalid:
        # judge the NORMALIZED (flattened) program: nesting was already repaired, so what is left is usually a
        # table op naming a row that is not in the table, or a bad step reference
        diag["failure"] = program_failure_reason(norm) or "table_row_not_found_or_invalid_step"
        return False, diag
    diag["program_valid"], diag["executed"] = True, result

    fact_vals = [v for v in (coerce_number(f.get("value")) for f in facts or []) if v is not None]
    # A plain 2 / 100 / -1 is exactly const_2 / const_100 / const_m1, which the DSL allows without evidence
    # (the model often writes divide(#0, 2) for an average). Only these 17 gold-attested constants are exempt.
    const_vals = [-1.0 if c == "m1" else float(c) for c in SAFE_CONSTS]
    diag["operands_grounded"] = all(
        l is not None and any(math.isclose(l, v, rel_tol=1e-9, abs_tol=1e-9) for v in fact_vals + const_vals)
        for l in program_literals(norm))

    parsed = parse_answer(answer)
    if isinstance(result, str):
        diag["answer_consistent"] = parsed["kind"] == "yesno" and parsed["value"] == result
    elif parsed["kind"] == "number":
        diag["answer_consistent"] = any(
            math.isclose(v, result, rel_tol=rel_tol, abs_tol=1e-5) for _, v in candidate_values(parsed))
    ok = bool(diag["answer_consistent"] and diag["operands_grounded"])
    if not ok:
        diag["failure"] = (answer_failure_reason(answer) if not diag["answer_consistent"] else None) \
            or ("answer_disagrees_with_program" if not diag["answer_consistent"] else "operand_not_in_facts")
    return ok, diag


def verify(facts, program, answer, evidence_by_id, table):
    """Returns (verification dict WITHOUT nli_entailment, diagnostics dict)."""
    fc = check_facts(facts, evidence_by_id)
    dm, ddiag = decision_consistency(program, answer, facts, table)
    verification = {"entity_match": fc["entity_match"], "unit_match": fc["unit_match"],
                    "temporal_match": fc["temporal_match"], "decision_match": dm}
    return verification, {"facts": fc["per_fact"], "decision": ddiag}

"""
Extraction + confidence via Cohere Command A+  (v3, 2026-11-03).

Changes vs v2 (found while re-reviewing v2 before building on it):
  - Span offsets are computed in the LOGPROB TOKEN-STREAM text, not in the stripped
    response text. v2 searched `_get_text()` output (which .strip()s) but walked
    offsets over the unstripped token stream: any leading whitespace would silently
    shift the span onto the wrong tokens.
  - full_coverage now requires covered_text == answer_text. v2 only checked that no
    token straddled the span boundary, which would not catch a shifted span.
  - The decoded answer span must equal the parsed JSON "answer" or the score is
    withheld (alignment_failed) instead of being returned unverified.
  - Every paid response is cached to disk (text + per-token logprobs). With a
    1,000-call/month budget a crash must never lose a paid response, and the
    Week 3 "mean vs summed logprob" sensitivity check needs per-token logprobs
    persisted anyway.
  - JSON-parse failure returns a flagged result (with raw text) instead of raising.
  - `cohere` is imported lazily so unit tests run without the SDK/network.
"""
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))
from llm.call_budget import check_and_increment  # noqa: E402

MODEL = "command-a-plus-05-2026"
CACHE_PATH = Path(__file__).parent.parent / "data" / "cache" / "cohere_responses.jsonl"

# answer LAST: empirically, answer-first made the model commit before reasoning
# (ETR/2007/page_36.pdf-2: answered 8.3% while its own reasoning derived 10.13%).
SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "reasoning": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["evidence", "reasoning", "answer"],
}

_UNUSABLE_CACHED = {"json_parse_error", "truncated_max_tokens"}
MAX_OUTPUT_TOKENS = 2500   # 900 truncated 7 of 10 real v2 responses (the model wrote ~800 tokens of prose first)
# the answer is normally a JSON string, but the model sometimes emits a bare number ("answer": 61.965): accept both
_ANSWER_KEY_RE = re.compile(r'"answer"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?))')

SYSTEM_PROMPT = (
    "You answer financial numerical questions using only the "
    "information provided. Return the result as JSON."
)

USER_TEMPLATE = (
    "{context}\n\nQuestion: {question}\n\n"
    "Return a JSON object with exactly these fields, in this order:\n"
    "1. evidence: ONLY the specific numbers or facts from the context "
    "needed to answer the question. No commentary.\n"
    "2. reasoning: perform the required reasoning/calculation step by "
    "step using those facts. End with the final computed value.\n"
    "3. answer: ONLY the final answer value reached by your reasoning. "
    "Do not add explanation.\n\n"
    "For numerical questions, identify exactly what quantity is being "
    "asked. Distinguish carefully between:\n"
    "- absolute change = new value - old value\n"
    "- percentage-point change = new percentage - old percentage\n"
    "- relative percentage change / growth rate = "
    "(new value - old value) / old value\n"
    "If the question asks for growth rate, percentage change, or "
    "relative change, do not stop at the absolute difference.\n\n"
    "Preserve the semantic answer form required by the question. "
    "The answer may be a number, decimal, percentage, yes, or no. "
    "Do not add units or explanations unless intrinsically part of "
    "the answer. Report the FULL PRECISION of your computed value â€” "
    "do not round to one or two decimal places. If your calculation "
    "produces repeating or long decimals, include at least 5 "
    "significant decimal digits (e.g. 10.1337% or 0.10134, not "
    "10.1%). Rounding for final comparison is handled downstream, "
    "not by you.\n\n"
    "Use only the supplied context and question. Do not assume "
    "access to a reference answer or reference program. Perform "
    "the calculation yourself."
)


# ---------------------------------------------------------------- response helpers
def _get_text(response):
    blocks = getattr(response.message, "content", []) or []
    texts = [getattr(b, "text", None) for b in blocks if getattr(b, "type", None) == "text"]
    return "\n".join(t for t in texts if t)


def _balanced_objects(text: str):
    """Every top-level {...} span in `text`, string- and escape-aware (braces inside JSON strings are ignored)."""
    spans, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
    return spans


def _parse_json(text: str, required=()) -> dict:
    """
    Parse the model's JSON, tolerating what real Cohere output does (observed 2026-11: pages of prose such as
    'We need to answer ...' BEFORE the JSON, and ```json fences).
      1. whole text is JSON                      -> use it
      2. else every balanced top-level {...}     -> take the LAST one that is a dict containing all `required`
         keys (the final answer, not a draft quoted in the prose); fall back to the last dict.
    Raises ValueError when nothing parses (e.g. the output was cut off before the JSON closed).
    """
    try:
        whole = json.loads(text)
        if isinstance(whole, dict):
            return whole
    except json.JSONDecodeError:
        pass
    found = []
    for a, b in _balanced_objects(text):
        try:
            obj = json.loads(text[a:b])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            found.append(obj)
    with_all = [o for o in found if set(required) <= o.keys()] if required else []
    if with_all:
        return with_all[-1]
    if found:
        return found[-1]
    raise ValueError("unparseable model JSON: no complete JSON object found in the response")


def _answer_span(lp_text: str):
    """(start, end) of the INNER content of the LAST "answer": "..." in lp_text, or None."""
    last = None
    for m in _ANSWER_KEY_RE.finditer(lp_text):
        last = m
    if last is None:
        return None
    g = 1 if last.group(1) is not None else 2
    return (last.start(g), last.end(g))


# Characters that may legitimately share a token with the answer's first/last character
# WITHOUT being part of the answer: JSON punctuation and whitespace. Real Cohere output
# (observed 2026-11-09, ETR/2007/page_36.pdf-2) emits the final '%' and the closing quote
# as ONE token '%"'.
_STRUCTURAL = set('"\\,:{}[] \n\t\r')


def _logprobs_in_span(items, lp_text: str, start: int, end: int):
    """
    Collect the tokens that carry the answer's characters, plus diagnostics.

    - strict tokens: lie entirely inside [start, end).
    - structurally-merged boundary tokens: straddle the span edge, but every character
      OUTSIDE the span is JSON punctuation/whitespace (e.g. '%"'). They are INCLUDED, and
      reported in `structural_boundary_included`, because dropping them would silently
      discard the answer's last content character (often the uncertain one).
    - unsafe boundary tokens: straddle the edge and carry NON-structural outside text
      (e.g. a token spanning reasoning text and the answer). Their probability cannot be
      attributed to the answer, so coverage fails closed.
    full_coverage = the included tokens' inside-text reproduces the answer exactly and
    there are no unsafe boundary tokens.
    """
    offset, used, merged, unsafe, inside_parts = 0, [], [], [], []
    for item in items:
        t = getattr(item, "text", "") or ""
        i0, i1 = offset, offset + len(t)
        offset = i1
        if i1 <= start or i0 >= end:
            continue                                     # entirely outside the span
        lo, hi = max(i0, start), min(i1, end)
        if i0 >= start and i1 <= end:
            used.append(item)
            inside_parts.append(lp_text[lo:hi])
            continue
        outside = t[: lo - i0] + t[hi - i0:]
        if outside and set(outside) <= _STRUCTURAL:
            used.append(item)
            merged.append(t)
            inside_parts.append(lp_text[lo:hi])
        else:
            unsafe.append(t)
    covered = "".join(inside_parts)
    answer_text = lp_text[start:end]
    return used, {
        "answer_span": [start, end],
        "answer_text": answer_text,
        "covered_text": covered,
        "n_items_used": len(used),
        "structural_boundary_included": merged,
        "unsafe_boundary_texts": unsafe,
        "full_coverage": (covered == answer_text) and not unsafe,
    }


def _failed(parsed, text, reason, diag=None, finish_reason=None):
    out = {**(parsed or {}), "raw_confidence": None, "confidence_method": "logprob",
           "alignment_failed": True, "alignment_reason": reason, "raw_text": text,
           "finish_reason": finish_reason, "prose_before_json": not text.lstrip().startswith(("{", "```"))}
    if diag is not None:
        out["alignment_diagnostics"] = diag
    return out



def process_response(response, required=None):
    required = SCHEMA["required"] if required is None else required
    """Pure function: API-shaped response -> result dict. Fully unit-testable offline."""

    text = _get_text(response)
    finish_reason = getattr(response, "finish_reason", None)
    fr = str(finish_reason).upper() if finish_reason is not None else ""

    prose_before = not text.lstrip().startswith(("{", "```"))

    try:
        parsed = _parse_json(text, required)
    except ValueError:
        # finish_reason is authoritative for max-token truncation.
        cut = "MAX_TOKENS" in fr or fr == "LENGTH"

        out = _failed(
            None,
            text,
            "truncated_max_tokens" if cut else "json_parse_error",
            finish_reason=finish_reason,
        )

        out["prose_before_json"] = prose_before
        out["truncation_suspected"] = bool(
            cut or (not fr and not text.rstrip().endswith("}"))
        )
        return out

    missing = set(required) - parsed.keys()

    if missing:
        return _failed(parsed, text, f"missing_fields:{sorted(missing)}")

    if not isinstance(parsed["answer"], str):
        parsed["answer"] = str(parsed["answer"])

    if not parsed["answer"].strip():
        return _failed(parsed, text, "empty_answer")

    # ---------------------------------------------------------
    # Logprob extraction
    # ---------------------------------------------------------

    items = getattr(response, "logprobs", None) or []

    if not items:
        return _failed(parsed, text, "no_logprobs")

    # Reconstruct the full stream, including any thinking tokens.
    full_lp_text = "".join(
        getattr(item, "text", "") or ""
        for item in items
    )

    # Locate the exact final response in the logprob stream.
    response_start = full_lp_text.rfind(text)

    if response_start < 0:
        return _failed(
            parsed,
            text,
            "text_logprob_mismatch",
            {
                "response_start": response_start,
                "response_length": len(text),
                "logprob_stream_length": len(full_lp_text),
            },
        )

    # Ensure there is no non-whitespace content after the final response.
    response_end = response_start + len(text)

    if full_lp_text[response_end:].strip():
        return _failed(
            parsed,
            text,
            "logprob_response_boundary_not_found",
            {
                "response_start": response_start,
                "response_end": response_end,
                "trailing_text": full_lp_text[response_end:],
            },
        )

    # Build cumulative token boundaries.
    offsets = [0]

    for item in items:
        token_text = getattr(item, "text", "") or ""
        offsets.append(offsets[-1] + len(token_text))

    # The response must start exactly between two token items.
    if response_start not in offsets:
        return _failed(
            parsed,
            text,
            "logprob_response_boundary_crosses_token",
            {
                "response_start": response_start,
                "logprob_stream_length": len(full_lp_text),
            },
        )

    boundary_index = offsets.index(response_start)

    # Remove thinking-prefix items without splitting tokens.
    final_items = items[boundary_index:]

    lp_text = "".join(
        getattr(item, "text", "") or ""
        for item in final_items
    )

    # ---------------------------------------------------------
    # Answer-token alignment
    # ---------------------------------------------------------

    span = _answer_span(lp_text)

    if span is None:
        return _failed(
            parsed,
            text,
            "answer_key_not_found_in_logprob_text",
        )

    start, end = span

    used, diag = _logprobs_in_span(
        final_items,
        lp_text,
        start,
        end,
    )

    diag["text_matches_logprob_text"] = (
        lp_text.strip() == text.strip()
    )

    diag["thinking_prefix_removed"] = response_start
    diag["final_response_token_count"] = len(final_items)

    # Confirm that the extracted answer matches parsed JSON.
    try:
        decoded = json.loads(
            '"' + diag["answer_text"] + '"'
        )
    except json.JSONDecodeError:
        decoded = None

    diag["answer_matches_parsed"] = (
        decoded == parsed["answer"]
    )

    # Collect answer-token log probabilities.
    token_logprobs = []

    for item in used:
        token_logprobs.extend(
            getattr(item, "logprobs", None) or []
        )

    diag["n_logprob_values"] = len(token_logprobs)

    if not token_logprobs:
        return _failed(
            parsed,
            text,
            "no_token_logprobs",
            diag,
        )

    if not diag["answer_matches_parsed"]:
        return _failed(
            parsed,
            text,
            "answer_mismatch",
            diag,
        )

    # ---------------------------------------------------------
    # Strict alignment checks
    # ---------------------------------------------------------

    if not diag["full_coverage"]:
        return _failed(
            parsed,
            text,
            "partial_coverage",
            diag,
        )

    if not diag["text_matches_logprob_text"]:
        return _failed(
            parsed,
            text,
            "text_logprob_mismatch",
            diag,
        )

    # ---------------------------------------------------------
    # Model-native confidence
    # exp(mean answer-token logprob)
    # ---------------------------------------------------------

    raw_confidence = math.exp(
        sum(token_logprobs) / len(token_logprobs)
    )

    return {
        **parsed,
        "raw_confidence": raw_confidence,
        "confidence_method": "logprob",
        "alignment_failed": False,
        "alignment_reason": None,
        "alignment_diagnostics": diag,
        "raw_text": text,
        "finish_reason": finish_reason,
        "prose_before_json": prose_before,
    }


# ---------------------------------------------------------------- paid-response cache
def _cache_key(cache_key, prompt_user, system_prompt=None):
    h = hashlib.sha1((MODEL + (system_prompt or SYSTEM_PROMPT) + prompt_user).encode("utf-8")).hexdigest()[:10]
    return f"{cache_key}|{h}"


def _cache_load():
    if not CACHE_PATH.exists():
        return {}
    out = {}
    for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["key"]] = rec
    return out


def _cache_store(key, response):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "key": key, "model": MODEL, "ts": time.time(), "max_tokens": MAX_OUTPUT_TOKENS, "text": _get_text(response),
        "finish_reason": (str(getattr(response, "finish_reason", None))
                          if getattr(response, "finish_reason", None) is not None else None),
        "items": [{"text": getattr(i, "text", ""), "logprobs": list(getattr(i, "logprobs", None) or [])}
                  for i in (getattr(response, "logprobs", None) or [])],
    }
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _response_from_cache(rec):
    return SimpleNamespace(
        message=SimpleNamespace(content=[SimpleNamespace(type="text", text=rec["text"])]),
        logprobs=[SimpleNamespace(text=i["text"], logprobs=i["logprobs"]) for i in rec["items"]],
        finish_reason=rec.get("finish_reason"),
    )


def _get_client():
    import cohere  # lazy: unit tests don't need the SDK
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("Set COHERE_API_KEY.")
    return cohere.ClientV2(api_key=api_key, log_warning_experimental_features=False)


# ---------------------------------------------------------------- extraction v2 (schema_v2-shaped output)
# Fields in generation order; `answer` stays LAST (see SCHEMA note above).
SCHEMA_V2 = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {"type": "object", "properties": {
            "entity": {"type": "string"}, "value": {"type": "number"}, "unit": {"type": "string"},
            "time": {"type": "string"}, "source_id": {"type": "string"}},
            "required": ["entity", "value", "unit", "time", "source_id"]}},
        "program": {"type": "string"},
        "reasoning": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["facts", "program", "reasoning", "answer"],
}
REQUIRED_V2 = ("facts", "program", "reasoning", "answer")

SYSTEM_PROMPT_V2 = (
    "You answer financial numerical questions using only the evidence blocks provided. "
    "Your ENTIRE response must be one JSON object and nothing else: the first character you write is '{' and the "
    "last is '}'. Do not write any analysis, planning, restatement of the task, or markdown before or after the "
    "JSON. Do your thinking inside the 'reasoning' field, in at most three short sentences."
)

USER_TEMPLATE_V2 = (
    "Evidence (each block starts with its id in square brackets):\n{evidence}\n\n"
    "Question: {question}\n\n"
    "Return a JSON object with exactly these fields, in this order:\n"
    "1. facts: a list of every number you use. Each fact has: entity (what the number measures, as worded in the "
    "evidence), value (a JSON number, never a string: no $, %, or commas; it is negative only if the evidence shows it with a minus sign or in parentheses, e.g. ( 5.2 ), otherwise positive), unit (\"percent\", \"usd\", "
    "\"usd millions\", \"thousands\", \"shares\", ... or \"\" if none), time (the year or period it refers to, "
    "or \"\" if none), source_id (the bracketed id of the evidence block it came from, e.g. \"text_3\" or "
    "\"table_2\").\n"
    "2. program: your calculation as a program. Operations: add, subtract, multiply, divide, exp, greater "
    "(each takes exactly two arguments) and table_max, table_min, table_sum, table_average (each takes the exact "
    "row label followed by the word none, e.g. table_average(net sales, none)). Write every step exactly as "
    "op(arg1, arg2) and separate steps with a comma AND a space. A later step may use an earlier step's result as "
    "#0, #1, ... but ONLY a step that already appeared before it (the first step is #0). Never put one call inside "
    "another. Write every number as a plain number exactly as in your facts (67.2, never const_67.2). The prefix "
    "const_ is allowed ONLY for these fixed constants: const_1 through const_10, const_100, const_1000, "
    "const_10000, const_100000, const_1000000, const_1000000000, and const_m1 (which means -1); for example "
    "const_100 turns a ratio into a percent, and const_3 averages three numbers. "
    "Example: subtract(57.6, 52.3), divide(#0, 52.3)\n"
    "3. reasoning: at most three short sentences. Do not introduce numbers that are not in facts.\n"
    "4. answer: ONLY the final answer value that your program computes. Do not add explanation. Write the number "
    "itself: never use ellipses ('...'), and never write a step reference such as #2.\n\n"
    "For numerical questions, identify exactly what quantity is being asked. Distinguish carefully between:\n"
    "- absolute change = new value - old value\n"
    "- percentage-point change = new percentage - old percentage\n"
    "- relative percentage change / growth rate = (new value - old value) / old value\n"
    "If the question asks for growth rate, percentage change, or relative change, do not stop at the absolute "
    "difference.\n\n"
    "Preserve the semantic answer form required by the question. The answer may be a number, decimal, percentage, "
    "yes, or no. Do not add units or explanations unless intrinsically part of the answer. Report the FULL "
    "PRECISION of your computed value: do not round to one or two decimal places; include at least 5 significant "
    "decimal digits for long decimals (e.g. 10.1337% or 0.10134, not 10.1%). Rounding for final comparison is "
    "handled downstream, not by you.\n\n"
    "Use only the supplied evidence and question. Do not assume access to a reference answer or reference program. "
    "Perform the calculation yourself."
)


def build_user_message_v2(evidence_blocks, question: str) -> str:
    """evidence_blocks: list of {"id", "text", ...} (retrieval.select_evidence output)."""
    blocks = "\n".join(f"[{b['id']}] {b['text']}" for b in evidence_blocks)
    return USER_TEMPLATE_V2.format(evidence=blocks, question=question)


def _run(system_prompt, user_msg, schema, required, cache_key):
    key = _cache_key(cache_key, user_msg, system_prompt) if cache_key else None
    if key:
        hit = _cache_load().get(key)
        if hit:
            cached = process_response(_response_from_cache(hit), required)
            if cached.get("alignment_reason") not in _UNUSABLE_CACHED:
                return {**cached, "from_cache": True}
            # a truncated / unparseable response must not be replayed forever: re-call (the new line supersedes it)
            print(f"[cache] unusable cached response ({cached.get('alignment_reason')}); calling the API again")
    check_and_increment(1, label=f"extract: {user_msg[-80:]!r}")
    response = _get_client().chat(
        model=MODEL,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
        response_format={"type": "json_object", "schema": schema},
        logprobs=True,
        thinking={"type": "enabled"},
        temperature=0.0,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    if key:
        _cache_store(key, response)  # persist BEFORE any processing can fail
    return {**process_response(response, required), "from_cache": False}


def extract_v2(question: str, evidence_blocks, dry_run: bool = False, cache_key: str = None) -> dict:
    """schema_v2-shaped extraction. cache_key = FinQA example id (repeat calls are free)."""
    if dry_run:
        return {"facts": [], "program": "", "reasoning": "[dry_run]", "answer": "0.2",
                "raw_confidence": 0.5, "confidence_method": "logprob", "dry_run": True}
    return _run(SYSTEM_PROMPT_V2, build_user_message_v2(evidence_blocks, question), SCHEMA_V2, REQUIRED_V2, cache_key)


def extract(question: str, context: str, dry_run: bool = False, cache_key: str = None) -> dict:
    """v1 (3-field) extraction, kept for the readiness tests. The pipeline uses extract_v2."""
    if dry_run:
        return {"evidence": "[dry_run]", "reasoning": "[dry_run]", "answer": "0.2",
                "raw_confidence": 0.5, "confidence_method": "logprob", "dry_run": True}
    return _run(SYSTEM_PROMPT, USER_TEMPLATE.format(context=context, question=question), SCHEMA,
                ("evidence", "reasoning", "answer"), cache_key)


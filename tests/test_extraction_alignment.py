import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import math

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm import extraction as ex


def build(answer_tokens, answer_lps, evidence="e", reasoning="r", leading_ws="",
          merge_close_quote=False, other_lp=-5.0):
    """Fake Cohere response whose token stream = prefix token + answer tokens + closing token."""
    pre = f'{leading_ws}{{"evidence":"{evidence}","reasoning":"{reasoning}","answer":"'
    toks = [(pre, other_lp)] + list(zip(answer_tokens, answer_lps))
    if merge_close_quote:
        t, lp = toks[-1]
        toks[-1] = (t + '"', lp)
        toks.append(("}", other_lp))
    else:
        toks.append(('"}', other_lp))
    text = "".join(t for t, _ in toks)
    return SimpleNamespace(
        message=SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]),
        logprobs=[SimpleNamespace(text=t, logprobs=[lp]) for t, lp in toks],
    )


def test_clean_alignment_and_geometric_mean():
    r = ex.process_response(build(["10", ".", "1341", "%"], [-0.1, -0.2, -0.3, -0.4]))
    assert not r["alignment_failed"] and r["alignment_reason"] is None
    d = r["alignment_diagnostics"]
    assert d["answer_text"] == "10.1341%" and d["covered_text"] == "10.1341%"
    assert d["full_coverage"] and d["n_logprob_values"] == 4
    assert abs(r["raw_confidence"] - math.exp(-0.25)) < 1e-12   # -5.0 structural tokens excluded


def test_leading_whitespace_does_not_shift_span():
    # v2 bug: offsets from the stripped text, tokens from the unstripped stream
    r = ex.process_response(build(["yes"], [-0.47], leading_ws="\n  "))
    assert not r["alignment_failed"]
    assert r["alignment_diagnostics"]["covered_text"] == "yes"
    assert abs(r["raw_confidence"] - math.exp(-0.47)) < 1e-12


def test_closing_quote_merged_into_last_token_is_included_and_flagged():
    # Real Cohere behaviour: the final '%' and the closing quote arrive as ONE token '%"'.
    # Dropping it would discard the uncertain '%' (-0.9) and inflate confidence to ~0.905.
    r = ex.process_response(build(["10.1337", "%"], [-0.1, -0.9], merge_close_quote=True))
    assert r["alignment_failed"] is False and r["alignment_reason"] is None
    d = r["alignment_diagnostics"]
    assert d["full_coverage"] is True
    assert d["structural_boundary_included"] == ['%"']
    assert d["answer_text"] == d["covered_text"] == "10.1337%"
    assert abs(r["raw_confidence"] - math.exp(-0.5)) < 1e-12      # BOTH tokens counted


def test_real_world_percent_token_stream_regression():
    # shape observed in the real run: 4 clean tokens + '%"' + '}'
    r = ex.process_response(build(["10", ".", "13", "37", "%"], [-0.01, -0.02, -0.03, -0.04, -0.05],
                                  merge_close_quote=True))
    assert not r["alignment_failed"]
    assert r["alignment_diagnostics"]["covered_text"] == "10.1337%"
    assert abs(r["raw_confidence"] - math.exp((-0.01 - 0.02 - 0.03 - 0.04 - 0.05) / 5)) < 1e-12  # mean, not sum


def test_unsafe_boundary_token_still_fails_closed():
    # a token that straddles the span start AND carries non-structural text (reasoning words)
    toks = [('{"evidence":"e","reasoning":"r","answer":"ye', -5.0), ('s"}', -0.2)]
    text = "".join(t for t, _ in toks)
    resp = SimpleNamespace(
        message=SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]),
        logprobs=[SimpleNamespace(text=t, logprobs=[lp]) for t, lp in toks])
    r = ex.process_response(resp)
    assert r["alignment_failed"] is True and r["alignment_reason"] == "partial_coverage"
    assert r["raw_confidence"] is None
    assert r["alignment_diagnostics"]["unsafe_boundary_texts"]
    assert r["answer"] == "yes"                                    # correctness still measurable


def test_response_text_vs_token_text_mismatch_fails_closed():
    resp = build(["yes"], [-0.3])
    compact = resp.message.content[0].text
    resp.message.content[0].text = json.dumps(json.loads(compact), indent=2)  # != token stream
    r = ex.process_response(resp)
    assert r["alignment_failed"] is True
    assert r["alignment_reason"] == "text_logprob_mismatch"
    assert r["raw_confidence"] is None
    assert r["answer"] == "yes"


def test_whitespace_only_difference_between_text_and_tokens_is_tolerated():
    # .strip() equality: leading/trailing whitespace alone must NOT fail a clean alignment
    r = ex.process_response(build(["yes"], [-0.47], leading_ws="\n  "))
    assert r["alignment_failed"] is False and r["raw_confidence"] is not None


def test_escaped_answer_key_inside_reasoning_is_ignored():
    reasoning = r'earlier I wrote \"answer\": \"no\" but that was wrong'
    r = ex.process_response(build(["yes"], [-0.2], reasoning=reasoning))
    assert not r["alignment_failed"]
    assert r["answer"] == "yes" and r["alignment_diagnostics"]["answer_text"] == "yes"


def test_no_logprobs_is_flagged():
    resp = build(["yes"], [-0.2])
    resp.logprobs = []
    r = ex.process_response(resp)
    assert r["alignment_failed"] and r["alignment_reason"] == "no_logprobs"


def test_empty_token_logprob_lists_do_not_divide_by_zero():
    resp = build(["yes"], [-0.2])
    for it in resp.logprobs:
        it.logprobs = []
    r = ex.process_response(resp)
    assert r["alignment_failed"] and r["alignment_reason"] == "no_token_logprobs"


def test_bad_json_returns_flagged_result_instead_of_raising():
    resp = SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text="not json")]),
                           logprobs=[])
    r = ex.process_response(resp)
    assert r["alignment_failed"] and r["alignment_reason"] == "json_parse_error"
    assert r["raw_text"] == "not json"


def test_missing_field():
    text = json.dumps({"evidence": "x", "answer": "yes"})
    resp = SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]),
                           logprobs=[SimpleNamespace(text=text, logprobs=[-1.0])])
    r = ex.process_response(resp)
    assert r["alignment_failed"] and r["alignment_reason"].startswith("missing_fields")


def test_cache_roundtrip_preserves_result_and_token_logprobs():
    resp = build(["10", ".", "1341", "%"], [-0.1, -0.2, -0.3, -0.4])
    live = ex.process_response(resp)
    old = ex.CACHE_PATH
    with tempfile.TemporaryDirectory() as d:
        ex.CACHE_PATH = Path(d) / "c" / "cache.jsonl"
        try:
            ex._cache_store("k|abc", resp)
            rec = ex._cache_load()["k|abc"]
            assert [i["logprobs"] for i in rec["items"]][1:5] == [[-0.1], [-0.2], [-0.3], [-0.4]]
            replay = ex.process_response(ex._response_from_cache(rec))
        finally:
            ex.CACHE_PATH = old
    assert replay["raw_confidence"] == live["raw_confidence"]
    assert replay["answer"] == live["answer"]


def test_dry_run_costs_nothing_and_needs_no_sdk():
    r = ex.extract("q", "c", dry_run=True)
    assert r["dry_run"] is True

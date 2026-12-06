"""Regression tests for the Issue 1/2/4 fixes (extraction parsing, resume policy, verification diagnostics).
Each case is taken from a real failure seen in data/runs/cohere_train_n400_seed13_k15."""
import json
from types import SimpleNamespace

import pytest

from llm import extraction as ex
from person_a_finqa import pipeline as pl
from person_a_finqa import verification_v2 as v2

GOOD = {"facts": [{"entity": "x", "value": 1, "unit": "", "time": "", "source_id": "text_0"}],
        "program": "add(1, 2)", "reasoning": "r", "answer": "3"}


def resp(text, finish=None):
    return SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]),
                           logprobs=[SimpleNamespace(text=text, logprobs=[-0.1] * 5)], finish_reason=finish)


# ------------------------------------------------------------------ Issue 1: parsing
def test_prose_before_json_is_parsed():
    text = "We need to answer the question. Let's compute.\n\n" + json.dumps(GOOD)
    assert ex._parse_json(text, ex.REQUIRED_V2)["answer"] == "3"


def test_code_fence_is_parsed():
    assert ex._parse_json("```json\n" + json.dumps(GOOD) + "\n```", ex.REQUIRED_V2)["program"] == "add(1, 2)"


def test_last_complete_object_wins_over_a_draft_in_the_prose():
    draft = '{"answer": "10.1%"}'
    text = f"Draft: {draft}\nFinal:\n" + json.dumps({**GOOD, "answer": "10.1337%"})
    assert ex._parse_json(text, ex.REQUIRED_V2)["answer"] == "10.1337%"


def test_braces_inside_strings_do_not_break_scanning():
    obj = {**GOOD, "reasoning": "set {a} and } stray"}
    assert ex._parse_json("preamble " + json.dumps(obj), ex.REQUIRED_V2)["reasoning"] == "set {a} and } stray"


def test_cut_off_json_raises():
    with pytest.raises(ValueError):
        ex._parse_json('We think... {"facts": [{"entity": "a", "value": 5', ex.REQUIRED_V2)


def test_max_tokens_finish_reason_is_reported_as_truncation():
    r = ex.process_response(resp('Analysis... {"facts": [', finish="MAX_TOKENS"), ex.REQUIRED_V2)
    assert r["alignment_reason"] == "truncated_max_tokens" and r["prose_before_json"] and r["truncation_suspected"]


def test_unknown_finish_reason_without_closing_brace_is_only_suspected():
    r = ex.process_response(resp("1. Analyze the request: the question asks"), ex.REQUIRED_V2)
    assert r["alignment_reason"] == "json_parse_error" and r["truncation_suspected"]


def test_prose_then_valid_json_gets_full_confidence_when_answer_span_aligns():
    text = "Thinking first.\n" + json.dumps(GOOD)
    items = [SimpleNamespace(text=c, logprobs=[-0.1]) for c in text]       # one token per character
    r = ex.process_response(SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]),
                                            logprobs=items, finish_reason="COMPLETE"), ex.REQUIRED_V2)
    assert not r["alignment_failed"] and r["answer"] == "3" and r["prose_before_json"]
    assert 0 < r["raw_confidence"] <= 1


def test_prompt_demands_json_only():
    assert "first character you write is '{'" in ex.SYSTEM_PROMPT_V2


# ------------------------------------------------------------------ Issue 2: resume policy
def row(status, reason=None, attempts=1):
    return {"status": status, "alignment_reason": reason, "attempts": attempts}


@pytest.mark.parametrize("reason", ["json_parse_error", "truncated_max_tokens", "missing_fields:['facts']",
                                    "empty_answer"])
def test_unusable_extraction_is_retried_only_when_asked(reason):
    assert not pl.needs_retry(row("incomplete", reason))              # deterministic at temperature 0: wasted call
    assert pl.needs_retry(row("incomplete", reason), retry_incomplete=True)


def test_error_is_retried():
    assert pl.needs_retry(row("error"))


def test_nli_only_gap_is_not_retried():
    assert not pl.needs_retry(row("incomplete", None))          # only nli_missing -> add_nli.py, no API call


def test_complete_is_not_retried():
    assert not pl.needs_retry(row("complete"))


def test_other_alignment_problem_only_with_flag():
    assert not pl.needs_retry(row("incomplete", "partial_coverage"))
    assert pl.needs_retry(row("incomplete", "partial_coverage"), retry_incomplete=True)


def test_nli_only_never_retried_even_with_flag():
    assert not pl.needs_retry(row("incomplete", None), retry_incomplete=True)


def test_attempt_cap_stops_budget_burn():
    assert not pl.needs_retry(row("incomplete", "json_parse_error", attempts=pl.MAX_ATTEMPTS), retry_incomplete=True)
    assert not pl.needs_retry(row("error", attempts=pl.MAX_ATTEMPTS))


def test_run_many_retries_api_errors_but_not_unusable_responses_or_nli_only(tmp_path):
    ex_ok = {"id": "A"}
    side = tmp_path / "r.sidecar.jsonl"
    side.write_text("\n".join(json.dumps(r) for r in [
        {"id": "A", "status": "error"},
        {"id": "B", "status": "incomplete", "alignment_reason": None, "incomplete_reasons": ["nli_missing"]},
        {"id": "C", "status": "incomplete", "alignment_reason": "truncated_max_tokens"},
    ]) + "\n")
    calls = []

    def fake_run_example(e, llm_fn, **kw):
        calls.append(e["id"])
        return None, {"id": e["id"], "status": "incomplete", "alignment_reason": None}

    orig = pl.run_example
    pl.run_example = fake_run_example
    try:
        out = pl.run_many([ex_ok, {"id": "B"}, {"id": "C"}], None, tmp_path / "r")
    finally:
        pl.run_example = orig
    assert calls == ["A"] and out[0]["attempts"] == 2 and out[0]["retried"]


# ------------------------------------------------------------------ Issue 4: verification
SWKS = {"table_1": "the balance as of september 30 2005 of pension adjustments is -1137 ( 1137 ) ;",
        "table_2": "the change in period of pension adjustments is 538 ;",
        "table_3": "the balance as of september 29 2006 of pension adjustments is $ -599 ( 599 ) ;",
        "table_6": "the balance as of september 28 2007 of pension adjustments is $ -214 ( 214 ) ;"}


def test_year_found_in_sibling_table_row_passes_temporal():
    f = {"entity": "change in period of pension adjustments", "value": 538, "unit": "thousands", "time": "2006",
         "source_id": "table_2"}
    out = v2.check_facts([f], {**SWKS, "text_0": "amounts are in thousands"})
    assert out["temporal_match"] and out["per_fact"][0]["time_via_table_context"]


def test_year_nowhere_in_table_still_fails_temporal():
    f = {"entity": "change in period of pension adjustments", "value": 538, "unit": "", "time": "2011",
         "source_id": "table_2"}
    assert not v2.check_facts([f], SWKS)["temporal_match"]


def test_text_block_does_not_borrow_table_years():
    ev = {**SWKS, "text_0": "pension adjustments rose to 538 last period"}
    f = {"entity": "pension adjustments", "value": 538, "unit": "", "time": "2006", "source_id": "text_0"}
    assert not v2.check_facts([f], ev)["temporal_match"]


def test_scale_stated_once_elsewhere_passes_unit():
    ev = {"text_0": "( in thousands )", **SWKS}
    f = {"entity": "change in period of pension adjustments", "value": 538, "unit": "thousands", "time": "",
         "source_id": "table_2"}
    assert v2.check_facts([f], ev)["unit_match"]


@pytest.mark.parametrize("prog,expected", [
    ("add(538, 159, 226)", "wrong_arity"),                                   # SWKS: 3-arg add is not FinQA DSL
    ("add(#0, #1), divide(#2, #3)", "forward_reference"),                    # HOLX
    ("divide(add(1, 2), 3)", "nested_call"),
    ("", "no_program"),
])
def test_program_failure_reasons(prog, expected):
    assert v2.program_failure_reason(prog).startswith(expected)


def test_decision_reason_distinguishes_step_reference_answer():          # IP: program is right, answer text is '#2'
    prog = "subtract(5, 3), add(#0, 1)"
    ok, diag = v2.decision_consistency(prog, "#1", [{"value": 5}, {"value": 3}, {"value": 1}], [])
    assert not ok and diag["failure"] == "answer_is_step_reference"


def test_decision_reason_ellipsis():
    ok, diag = v2.decision_consistency("divide(11, 12)", "0.916...", [{"value": 11}, {"value": 12}], [])
    assert not ok and diag["failure"] == "answer_has_ellipsis"


def test_decision_match_still_true_for_consistent_answer():
    ok, diag = v2.decision_consistency("subtract(57.6, 52.3), divide(#0, 52.3)", "0.10134",
                                       [{"value": 57.6}, {"value": 52.3}], [])
    assert ok and diag["failure"] is None


def test_plain_standard_constant_literal_is_grounded():                  # ADBE: divide(#0, 2) for an average
    ok, diag = v2.decision_consistency("add(0, 40), divide(#0, 2)", "20", [{"value": 0}, {"value": 40}], [])
    assert ok and diag["failure"] is None


def test_non_standard_ungrounded_literal_still_fails():
    ok, diag = v2.decision_consistency("add(0, 40), divide(#0, 13)", "3.076923", [{"value": 0}, {"value": 40}], [])
    assert not ok and diag["failure"] == "operand_not_in_facts"


# ------------------------------------------------------------------ round 2 (found in the real 10-example Cohere run)
def test_nested_call_is_flattened_and_executes():                         # LMT
    ok, diag = v2.decision_consistency("divide(subtract(645, 713), 713)", "-0.095372",
                                       [{"value": 645}, {"value": 713}], [])
    assert diag["normalized_program"] == "subtract(645, 713), divide(#0, 713)" and ok


def test_nested_table_ops_flatten():                                      # ADBE
    p = "add(table_min(a b c, none), table_max(a b c, none))"
    assert v2.normalize_program(p) == "table_min(a b c, none), table_max(a b c, none), add(#0, #1)"


def test_unbalanced_nesting_is_rejected():
    assert v2.normalize_program("divide(subtract(1, 2), 3") is None


def test_forward_reference_still_fails():                                 # D, SNPS: genuine program errors
    ok, diag = v2.decision_consistency("subtract(#1, #0)", "6664", [{"value": 1}], [])
    assert not ok and diag["failure"].startswith("forward_reference")


def test_answer_that_disagrees_with_its_own_program_fails():              # RCL: .29361702 vs 5540000/18800000
    ok, diag = v2.decision_consistency("divide(5540000, 18800000)", ".29361702",
                                       [{"value": 5540000}, {"value": 18800000}], [])
    assert not ok and diag["failure"] == "answer_disagrees_with_program"


def test_five_significant_digits_still_consistent():
    ok, _ = v2.decision_consistency("subtract(57.6, 52.3), divide(#0, 52.3)", "0.10134",
                                    [{"value": 57.6}, {"value": 52.3}], [])
    assert ok


def test_entity_match_with_fused_words_in_source():                       # RCL: 'europeancruiseguests'
    text = "the 2010 of globalcruiseguests ( 1 ) is 18800000 ; the 2010 of europeancruiseguests ( 3 ) is 5540000 ;"
    assert v2.entity_supported("european cruise guests", text)
    assert v2.entity_supported("global cruise guests", text)


def test_fused_words_fallback_is_not_a_free_pass():
    assert not v2.entity_supported("european cruise guests", "the 2010 of northamericancruiseguests is 10781000 ;")


def test_year_in_surrounding_text_passes_temporal_for_table_fact():       # AOS
    ev = {"text_1": "as of december 31 , 2010 no shares had been repurchased .",
          "table_1": "( dollars in millions ) the long-term debt of total is $ 261.0 ;"}
    f = {"entity": "long-term debt total", "value": 261.0, "unit": "usd millions", "time": "december 31, 2010",
         "source_id": "table_1"}
    assert v2.check_facts([f], ev)["temporal_match"]


def test_empty_answer_withholds_confidence():                             # AOS: answer '' got confidence 0.70
    text = json.dumps({**GOOD, "answer": ""})
    r = ex.process_response(resp(text, "COMPLETE"), ex.REQUIRED_V2)
    assert r["alignment_failed"] and r["alignment_reason"] == "empty_answer"


def test_bare_numeric_answer_gets_confidence():                           # PNC: answer_key_not_found
    text = '{"facts": [], "program": "add(1, 2)", "reasoning": "r", "answer": 61.965}'
    items = [SimpleNamespace(text=c, logprobs=[-0.1]) for c in text]
    r = ex.process_response(SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]),
                                            logprobs=items, finish_reason="COMPLETE"), ex.REQUIRED_V2)
    assert not r["alignment_failed"] and r["answer"] == "61.965" and r["raw_confidence"] > 0


def test_table_op_on_missing_row_is_labelled_not_nested():               # ADBE
    ok, diag = v2.decision_consistency("add(table_min(no such row, none), table_max(no such row, none))", "20",
                                       [{"value": 1}], [["", "2011"], ["real row", "5"]])
    assert not ok and diag["failure"] == "table_row_not_found_or_invalid_step"


def test_missing_key_error_does_not_use_up_attempts():
    r = {"status": "error", "error": "RuntimeError: Set COHERE_API_KEY.", "attempts": 4}
    assert pl.effective_attempts(r) == 0 and pl.needs_retry(r)


def test_real_api_errors_still_capped():
    r = {"status": "error", "error": "InternalServerError", "attempts": pl.MAX_ATTEMPTS}
    assert not pl.needs_retry(r)


# ------------------------------------------------------------------ rate limits (real: 398/398 test calls got 429)
class _RateLimited(Exception):
    pass


_RateLimited.__name__ = "TooManyRequestsError"


def test_rate_limited_call_waits_and_retries_same_example(monkeypatch):
    sleeps, calls = [], []
    monkeypatch.setattr(ex.time, "sleep", lambda s: sleeps.append(s))

    class C:
        def chat(self, **kw):
            calls.append(1)
            if len(calls) < 3:
                raise _RateLimited("429")
            return "OK"
    assert ex._chat_with_backoff(C()) == "OK"
    assert len(calls) == 3 and ex.RATE_LIMIT_BACKOFF_S[0] in sleeps and ex.RATE_LIMIT_BACKOFF_S[1] in sleeps


def test_non_transient_error_is_not_retried(monkeypatch):
    monkeypatch.setattr(ex.time, "sleep", lambda s: None)

    class C:
        def chat(self, **kw):
            raise ValueError("bad request")
    with pytest.raises(ValueError):
        ex._chat_with_backoff(C())


def test_rate_limit_errors_do_not_use_up_attempts():
    r = {"status": "error", "error": "TooManyRequestsError: headers: {...}", "attempts": 3}
    assert pl.effective_attempts(r) == 0 and pl.needs_retry(r)


def test_batch_stops_after_consecutive_errors(tmp_path):
    exs = [{"id": f"e{i}"} for i in range(30)]
    n = []

    def boom(e, llm_fn, **kw):
        n.append(1)
        raise RuntimeError("TooManyRequestsError")
    orig = pl.run_example
    pl.run_example = boom
    try:
        pl.run_many(exs, None, tmp_path / "r")
    finally:
        pl.run_example = orig
    assert len(n) == pl.MAX_CONSECUTIVE_ERRORS

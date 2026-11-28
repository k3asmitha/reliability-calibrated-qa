import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm import extraction as ex


def build_v2(answer_tokens, answer_lps, drop=None):
    obj = {"facts": [{"entity": "debt to capital", "value": 57.6, "unit": "percent", "time": "2007",
                      "source_id": "table_1"}],
           "program": "subtract(57.6, 52.3), divide(#0, 52.3)", "reasoning": "r", "answer": "X"}
    if drop:
        obj.pop(drop)
    text = json.dumps(obj, separators=(",", ":"))
    pre = text[: text.index('"X"') + 1]            # up to and including the opening quote of the answer value
    toks = [(pre, -5.0)] + list(zip(answer_tokens, answer_lps)) + [('"}', -5.0)]
    full = "".join(t for t, _ in toks)
    return SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text=full)]),
                           logprobs=[SimpleNamespace(text=t, logprobs=[lp]) for t, lp in toks])


def test_v2_response_parses_and_scores_only_the_answer_tokens():
    r = ex.process_response(build_v2(["10", ".", "1337", "%"], [-0.1, -0.1, -0.2, -0.2]), ex.REQUIRED_V2)
    assert not r["alignment_failed"], r
    assert r["facts"][0]["source_id"] == "table_1" and r["program"].startswith("subtract(")
    assert abs(r["raw_confidence"] - math.exp(-0.15)) < 1e-12


def test_v2_missing_program_field_is_flagged():
    r = ex.process_response(build_v2(["10"], [-0.1], drop="program"), ex.REQUIRED_V2)
    assert r["alignment_failed"] and r["alignment_reason"].startswith("missing_fields")


def test_user_message_has_id_labelled_blocks_question_and_key_instructions():
    ev = [{"id": "text_3", "text": "revenue rose ."}, {"id": "table_2", "text": "the a of b is 5 ;"}]
    m = ex.build_user_message_v2(ev, "what is x?")
    assert "[text_3] revenue rose ." in m and "[table_2] the a of b is 5 ;" in m
    assert "Question: what is x?" in m
    for needle in ("facts:", "program:", "source_id", "FULL PRECISION", "const_100"):
        assert needle in m


def test_schema_v2_keeps_answer_last():
    assert list(ex.SCHEMA_V2["properties"])[-1] == "answer"
    assert list(ex.SCHEMA_V2["properties"]) == ["facts", "program", "reasoning", "answer"]


def test_cache_key_depends_on_system_prompt_and_message():
    a = ex._cache_key("id1", "msg", ex.SYSTEM_PROMPT)
    b = ex._cache_key("id1", "msg", ex.SYSTEM_PROMPT_V2)
    c = ex._cache_key("id1", "msg2", ex.SYSTEM_PROMPT_V2)
    assert len({a, b, c}) == 3


def test_extract_v2_dry_run_needs_no_sdk_or_budget():
    r = ex.extract_v2("q", [], dry_run=True)
    assert r["dry_run"] is True


def test_prompt_pins_the_formatting_failures_seen_in_the_groq_panel():
    m = ex.build_user_message_v2([{"id": "table_1", "text": "x"}], "q?")
    for needle in ("JSON number, never a string", "never const_67.2", "comma AND a space",
                   "ONLY a step that already appeared", "Never put one call inside",
                   "table_average(net sales, none)", "const_1000000", "minus sign or in parentheses"):
        assert needle in m, needle


import tempfile  # noqa: E402


def test_truncated_response_is_named_as_truncation():
    resp = SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text='{"facts": [{"entity": "x", "val')]),
                           logprobs=[], finish_reason="MAX_TOKENS")
    r = ex.process_response(resp, ex.REQUIRED_V2)
    assert r["alignment_failed"] and r["alignment_reason"] == "truncated_max_tokens"
    assert r["finish_reason"] == "MAX_TOKENS" and r["raw_text"].startswith('{"facts"')


def test_unusable_cached_response_is_recalled_not_replayed_forever():
    bad = SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text='{"facts": [{"ent')]),
                          logprobs=[], finish_reason="MAX_TOKENS")
    good = build_v2(["10", ".", "1337", "%"], [-0.1, -0.1, -0.2, -0.2])
    calls = []

    class FakeClient:
        def chat(self, **kw):
            calls.append(kw["max_tokens"])
            return good
    old = (ex.CACHE_PATH, ex._get_client, ex.check_and_increment)
    with tempfile.TemporaryDirectory() as d:
        ex.CACHE_PATH = Path(d) / "c.jsonl"
        ex._get_client = lambda: FakeClient()
        ex.check_and_increment = lambda *a, **k: None
        try:
            key = ex._cache_key("id1", "MSG", ex.SYSTEM_PROMPT_V2)
            ex._cache_store(key, bad)                                              # the truncated response is on disk
            first = ex._run(ex.SYSTEM_PROMPT_V2, "MSG", ex.SCHEMA_V2, ex.REQUIRED_V2, "id1")
            assert first["from_cache"] is False and not first["alignment_failed"] and len(calls) == 1
            second = ex._run(ex.SYSTEM_PROMPT_V2, "MSG", ex.SCHEMA_V2, ex.REQUIRED_V2, "id1")
            assert second["from_cache"] is True and len(calls) == 1                 # the GOOD one is now served free
        finally:
            ex.CACHE_PATH, ex._get_client, ex.check_and_increment = old
    assert calls[0] == ex.MAX_OUTPUT_TOKENS >= 2000


def test_prompt_forbids_ellipsis_and_step_reference_answers_and_long_reasoning():
    m = ex.build_user_message_v2([{"id": "table_1", "text": "x"}], "q?")
    for needle in ("at most three short sentences", "never use ellipses", "step reference such as #2"):
        assert needle in m, needle

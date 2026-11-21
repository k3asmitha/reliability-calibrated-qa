import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa import pipeline as pl

EXAMPLE = {
    "id": "ETR/2007/page_36.pdf-2",
    "pre_text": ["the debt to capital ratio is discussed below .", "unrelated sentence about plants ."],
    "post_text": [],
    "table": [["", "2007", "2006"], ["debt to capital", "57.6%", "52.3%"]],
    "qa": {"question": "what is the growth rate of debt to capital ratio from 2006 to 2007?",
           "answer": "10.1%", "exe_ans": 0.10134,
           "program": "subtract(57.6, 52.3), divide(#0, 52.3)",
           "gold_inds": {"table_1": "the debt to capital of 2007 is 57.6% ;"}},
}


def overlap_scorer(td, tq):
    q = set(tq)
    return [float(sum(t in q for t in d)) for d in td]


def good_llm(question, evidence, key):
    return {"facts": [{"entity": "debt to capital", "value": 57.6, "unit": "percent", "time": "2007",
                       "source_id": "table_1"},
                      {"entity": "debt to capital", "value": 52.3, "unit": "percent", "time": "2006",
                       "source_id": "table_1"}],
            "program": "subtract(57.6, 52.3), divide(#0, 52.3)", "reasoning": "r", "answer": "10.1337%",
            "raw_confidence": 0.99, "alignment_failed": False, "alignment_reason": None, "from_cache": False}


def test_end_to_end_record_matches_schema_v2_shape():
    rec, side = pl.run_example(EXAMPLE, good_llm, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.8)
    assert set(rec) == {"domain", "question", "evidence", "retrieval_score", "retrieval_margin", "facts",
                        "decision_procedure", "raw_confidence", "confidence_method", "verification",
                        "gold_answer", "is_correct"}
    assert set(rec["verification"]) == {"entity_match", "unit_match", "temporal_match", "nli_entailment",
                                        "decision_match"}
    assert rec["is_correct"] is True and rec["gold_answer"] == "0.10134"
    assert all(rec["verification"][k] for k in ("entity_match", "unit_match", "temporal_match", "decision_match"))
    assert rec["decision_procedure"]["operation"] == "subtract+divide"
    assert side["status"] == "complete" and side["match_how"] == "percent_as_decimal"
    assert side["retrieval_all_gold_in_evidence"] is True
    # optional: validate against the real frozen schema when jsonschema + the file are available
    schema_path = Path(__file__).resolve().parent.parent / "schema" / "schema_v2.json"
    try:
        import jsonschema
    except ImportError:
        return
    if schema_path.exists():
        jsonschema.validate(rec, json.loads(schema_path.read_text()))


def test_without_nli_the_example_is_incomplete_not_dropped():
    rec, side = pl.run_example(EXAMPLE, good_llm, k=3, scorer=overlap_scorer)
    assert side["status"] == "incomplete" and "nli_missing" in side["incomplete_reasons"]
    assert rec["verification"]["nli_entailment"] is None


def test_withheld_confidence_marks_incomplete_but_correctness_still_measured():
    def llm(q, ev, key):
        r = good_llm(q, ev, key)
        r.update(raw_confidence=None, alignment_failed=True, alignment_reason="partial_coverage")
        return r
    rec, side = pl.run_example(EXAMPLE, llm, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.5)
    assert side["status"] == "incomplete" and "alignment:partial_coverage" in side["incomplete_reasons"]
    assert rec["is_correct"] is True and rec["raw_confidence"] is None


def test_wrong_answer_is_labelled_incorrect_but_gold_never_changes_features():
    def bad(q, ev, key):
        r = good_llm(q, ev, key)
        r["answer"] = "10.1337%"
        return r
    base, _ = pl.run_example(EXAMPLE, bad, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.5)
    other = json.loads(json.dumps(EXAMPLE))
    other["qa"]["exe_ans"], other["qa"]["answer"] = 0.5, "50%"           # different gold, same everything else
    changed, _ = pl.run_example(other, bad, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.5)
    assert base["is_correct"] is True and changed["is_correct"] is False
    # LEAKAGE GUARD: every feature the calibrator sees must be identical regardless of gold
    for key in ("retrieval_score", "retrieval_margin", "raw_confidence", "verification", "facts"):
        assert base[key] == changed[key], key


def test_run_many_writes_both_files_resumes_and_survives_errors():
    calls = []

    def flaky(q, ev, key):
        calls.append(key)
        if key == "boom":
            raise ValueError("api exploded")
        return good_llm(q, ev, key)
    boom = json.loads(json.dumps(EXAMPLE)); boom["id"] = "boom"
    with tempfile.TemporaryDirectory() as d:
        prefix = str(Path(d) / "run")
        side = pl.run_many([EXAMPLE, boom], flaky, prefix, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
        assert [s["status"] for s in side] == ["complete", "error"]
        recs = Path(prefix + ".records.jsonl").read_text().strip().splitlines()
        assert len(recs) == 1                                   # only the complete one reaches the calibrator
        again = pl.run_many([EXAMPLE, boom], flaky, prefix, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
        assert calls.count("ETR/2007/page_36.pdf-2") == 1            # completed example is NOT re-run
        assert calls.count("boom") == 2 and [s["status"] for s in again] == ["error"]   # errored one IS retried
        assert "alignment" in pl.summarize(side)


def test_budget_guard_stops_the_batch_without_losing_finished_work():
    def llm(q, ev, key):
        if key == "stop":
            raise RuntimeError("Cohere call budget guard: ...")
        return good_llm(q, ev, key)
    stop = json.loads(json.dumps(EXAMPLE)); stop["id"] = "stop"
    after = json.loads(json.dumps(EXAMPLE)); after["id"] = "after"
    with tempfile.TemporaryDirectory() as d:
        side = pl.run_many([EXAMPLE, stop, after], llm, str(Path(d) / "r"), k=3, scorer=overlap_scorer,
                           nli_fn=lambda p, h: 0.7)
        assert [s["id"] for s in side] == ["ETR/2007/page_36.pdf-2"]


def test_resume_retries_errored_examples():
    flaky_state = {"fail": True}

    def llm(q, ev, key):
        if flaky_state["fail"]:
            raise ValueError("temporary glitch")
        return good_llm(q, ev, key)
    with tempfile.TemporaryDirectory() as d:
        prefix = str(Path(d) / "r")
        first = pl.run_many([EXAMPLE], llm, prefix, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
        assert first[0]["status"] == "error"
        flaky_state["fail"] = False
        second = pl.run_many([EXAMPLE], llm, prefix, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
        assert [s["status"] for s in second] == ["complete"]          # the errored one was retried, not skipped
        assert len(Path(prefix + ".records.jsonl").read_text().strip().splitlines()) == 1


def test_auth_error_aborts_the_batch_immediately():
    calls = []

    def llm(q, ev, key):
        calls.append(key)
        raise RuntimeError("AuthenticationError: Error code: 401 - {'error': {'message': 'Invalid API Key'}}")
    other = json.loads(json.dumps(EXAMPLE)); other["id"] = "second"
    with tempfile.TemporaryDirectory() as d:
        side = pl.run_many([EXAMPLE, other], llm, str(Path(d) / "r"), k=3, scorer=overlap_scorer)
        assert side == [] and len(calls) == 1                         # stopped after the first failure
        assert not Path(d, "r.sidecar.jsonl").exists()                # nothing poisoned the resume file


def test_nli_premise_is_only_the_cited_blocks():
    seen = {}

    def nli(premise, hypothesis):
        seen["premise"], seen["hyp"] = premise, hypothesis
        return 0.6
    rec, side = pl.run_example(EXAMPLE, good_llm, k=3, scorer=overlap_scorer, nli_fn=nli)
    assert side["nli_premise_ids"] == ["table_1"]
    assert seen["premise"] == "the debt to capital of 2007 is 57.6% ; the debt to capital of 2006 is 52.3% ;"
    assert "10.1337%" in seen["hyp"]


def test_record_travels_inside_the_sidecar_line_and_records_file_is_derived():
    with tempfile.TemporaryDirectory() as d:
        prefix = str(Path(d) / "r")
        pl.run_many([EXAMPLE], good_llm, prefix, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
        line = json.loads(Path(prefix + ".sidecar.jsonl").read_text().strip().splitlines()[0])
        assert line["status"] == "complete" and line["record"]["is_correct"] is True   # ONE write, both parts
        before = Path(prefix + ".records.jsonl").read_text()
        Path(prefix + ".records.jsonl").unlink()                                       # lose the derived file...
        assert pl.export_records(prefix) == 1
        assert Path(prefix + ".records.jsonl").read_text() == before                    # ...regenerate it exactly


def test_truncated_last_sidecar_line_is_treated_as_not_done_and_rerun():
    other = json.loads(json.dumps(EXAMPLE)); other["id"] = "crashed"
    with tempfile.TemporaryDirectory() as d:
        prefix = str(Path(d) / "r")
        pl.run_many([EXAMPLE], good_llm, prefix, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
        with open(prefix + ".sidecar.jsonl", "a") as f:
            f.write('{"id": "crashed", "status": "comple')                              # simulated crash mid-write
        calls = []

        def llm(q, ev, key):
            calls.append(key)
            return good_llm(q, ev, key)
        side = pl.run_many([EXAMPLE, other], llm, prefix, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
        assert calls == ["crashed"] and [s["status"] for s in side] == ["complete"]
        assert len(Path(prefix + ".records.jsonl").read_text().strip().splitlines()) == 2


def test_numeric_string_fact_values_are_coerced_in_the_record():
    def llm(q, ev, key):
        r = good_llm(q, ev, key)
        for f in r["facts"]:
            f["value"] = str(f["value"])                      # what the Groq panel's JSON mode produced
        return r
    rec, side = pl.run_example(EXAMPLE, llm, k=3, scorer=overlap_scorer, nli_fn=lambda p, h: 0.7)
    assert [f["value"] for f in rec["facts"]] == [57.6, 52.3]
    assert "fact_value_not_numeric" not in side["incomplete_reasons"]
    assert rec["verification"]["entity_match"] is True

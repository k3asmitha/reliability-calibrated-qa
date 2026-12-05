import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from person_a_finqa import pipeline as pl
from person_a_finqa.add_nli import add_nli
from person_a_finqa.analyze_run import auroc, point_biserial, load_rows, report
from tests.test_pipeline import EXAMPLE, good_llm, overlap_scorer


def test_auroc_known_values():
    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [True, True, False, False]) == 0.5            # ties count half
    assert auroc([1.0, 2.0], [True, True]) is None                                    # one class only


def test_point_biserial_known_values():
    assert abs(point_biserial([1, 1, 0, 0], [True, True, False, False]) - 1.0) < 1e-12
    assert abs(point_biserial([0, 0, 1, 1], [True, True, False, False]) + 1.0) < 1e-12
    assert point_biserial([1, 1, 1], [True, False, True]) is None                    # constant feature


def _run_without_nli(d):
    prefix = str(Path(d) / "r")
    pl.run_many([EXAMPLE], good_llm, prefix, k=3, scorer=overlap_scorer)             # no nli_fn -> incomplete
    return prefix


def test_add_nli_completes_examples_that_only_lacked_nli():
    with tempfile.TemporaryDirectory() as d:
        prefix = _run_without_nli(d)
        assert Path(prefix + ".records.jsonl").read_text() == ""                     # nothing complete yet
        seen = {}

        def nli(premise, hypothesis):
            seen["p"], seen["h"] = premise, hypothesis
            return 0.83
        out = add_nli(prefix, nli)
        assert out == {"updated": 1, "skipped_no_premise": 0, "records_now": 1}
        rec = json.loads(Path(prefix + ".records.jsonl").read_text().strip())
        assert rec["verification"]["nli_entailment"] == 0.83
        assert seen["p"] == "the debt to capital of 2007 is 57.6% ; the debt to capital of 2006 is 52.3% ;"
        assert '10.1337%' in seen["h"]
        assert add_nli(prefix, nli)["updated"] == 0                                  # idempotent
        assert pl._read_sidecar(prefix + ".sidecar.jsonl")[EXAMPLE["id"]]["status"] == "complete"


def test_add_nli_leaves_other_incomplete_reasons_in_place():
    def llm(q, ev, key):
        r = good_llm(q, ev, key)
        r.update(raw_confidence=None, alignment_failed=True, alignment_reason="partial_coverage")
        return r
    with tempfile.TemporaryDirectory() as d:
        prefix = str(Path(d) / "r")
        pl.run_many([EXAMPLE], llm, prefix, k=3, scorer=overlap_scorer)
        add_nli(prefix, lambda p, h: 0.5)
        row = pl._read_sidecar(prefix + ".sidecar.jsonl")[EXAMPLE["id"]]
        assert row["status"] == "incomplete" and row["incomplete_reasons"] == ["alignment:partial_coverage"]
        assert row["verification"]["nli_entailment"] == 0.5                          # score kept for analysis
        assert Path(prefix + ".records.jsonl").read_text() == ""                     # still not calibrator-eligible


def test_analyze_report_runs_on_a_real_sidecar(capsys=None):
    with tempfile.TemporaryDirectory() as d:
        prefix = _run_without_nli(d)
        rows = load_rows(prefix)
        assert len(rows) == 1 and rows[0]["is_correct"] is True and rows[0]["retrieval_score"] is not None
        report(prefix)                                                              # must not raise


# ---------------------------------------------------------------- run_pipeline guards
from person_a_finqa.run_pipeline import check_test_guard, output_prefix  # noqa: E402


def test_split_is_part_of_the_output_name():
    a = output_prefix("/r", "cohere", "train", 400, 13, 15)
    b = output_prefix("/r", "cohere", "dev", 400, 13, 15)
    assert a != b and "train" in a and "dev" in b


def test_test_split_needs_the_flag_and_can_only_be_run_once():
    with tempfile.TemporaryDirectory() as d:
        marker = Path(d) / ".test_run_started"
        check_test_guard("train", "p1", marker, False)                      # non-test splits are unaffected
        for bad in (lambda: check_test_guard("test", "p1", marker, False),):
            try:
                bad()
            except SystemExit:
                pass
            else:
                raise AssertionError("test split ran without --final-test")
        check_test_guard("test", "p1", marker, True)                        # first run: allowed, marker written
        check_test_guard("test", "p1", marker, True)                        # SAME prefix (resume after a crash): allowed
        try:
            check_test_guard("test", "p2", marker, True)                    # a second, different test run
        except SystemExit:
            pass
        else:
            raise AssertionError("a second test run with a different config was allowed")


from person_a_finqa.add_nli import build_nli_pair  # noqa: E402
from person_a_finqa.export_nli_pairs import export  # noqa: E402


def test_export_nli_pairs_matches_the_pipeline_construction_exactly():
    with tempfile.TemporaryDirectory() as d:
        prefix = _run_without_nli(d)
        out = str(Path(d) / "pairs.jsonl")
        n, skipped = export(prefix, out)
        assert (n, skipped) == (1, 0)
        pair = json.loads(Path(out).read_text().strip())
        row = pl._read_sidecar(prefix + ".sidecar.jsonl")[EXAMPLE["id"]]
        assert (pair["premise"], pair["hypothesis"]) == build_nli_pair(row)       # one source of truth
        assert pair["premise_ids"] == ["table_1"] and pair["is_correct"] is True
        assert set(pair) == {"id", "question", "answer", "premise", "hypothesis", "premise_ids",
                             "premise_chars", "is_correct"}


def test_sidecar_records_why_a_response_failed():
    def llm(q, ev, key):
        r = good_llm(q, ev, key)
        r.update(raw_confidence=None, alignment_failed=True, alignment_reason="truncated_max_tokens",
                 finish_reason="MAX_TOKENS", raw_text='{"facts": [' + "x" * 300)
        return r
    rec, side = pl.run_example(EXAMPLE, llm, k=3, scorer=overlap_scorer)
    assert side["finish_reason"] == "MAX_TOKENS" and side["raw_text_len"] == 311 and len(side["raw_text_tail"]) == 200

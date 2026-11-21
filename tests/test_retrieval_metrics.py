import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.retrieval_recall import get_documents, get_gold_ids, evaluate_ranking


def _ex(gold_ids, pre=("a", "b"), post=("c",), table=(("h", "x"), ("r1", "1"))):
    return {"pre_text": list(pre), "post_text": list(post), "table": [list(r) for r in table],
            "qa": {"question": "q?", "gold_inds": {g: "t" for g in gold_ids}}}


def test_text_ids_span_pre_then_post_and_empty_items_still_advance_index():
    ex = {"pre_text": ["a", "", "c"], "post_text": ["d"], "table": [["h", "1"]], "qa": {}}
    ids = [d["id"] for d in get_documents(ex)]
    assert ids == ["text_0", "text_2", "text_3", "table_0"]      # '' consumed index 1


def test_any_vs_all_recall_differ_when_two_gold_items_are_needed():
    ex = _ex(["text_0", "table_1"])
    # ranker puts text_0 first, then text_1, text_2, table_0, table_1  (candidate order below)
    cand = [d["id"] for d in get_documents(ex)]
    order = [cand.index(i) for i in ["text_0", "text_1", "text_2", "table_0", "table_1"]]
    res = evaluate_ranking([ex], lambda q, docs: order, ks=(1, 3, 5))
    assert res["any"][1] == 1 and res["all"][1] == 0      # one of two found at k=1
    assert res["any"][3] == 1 and res["all"][3] == 0
    assert res["all"][5] == 1                              # both within top 5


def test_missing_gold_ids_counted_and_never_all_hit():
    ex = _ex(["text_0", "text_99"])
    res = evaluate_ranking([ex], lambda q, docs: list(range(len(docs))), ks=(5,))
    assert res["gold_missing_from_candidates"] == 1
    assert res["any"][5] == 1 and res["all"][5] == 0


def test_examples_without_gold_or_question_are_skipped():
    no_gold = _ex([])
    no_q = _ex(["text_0"]); no_q["qa"]["question"] = " "
    res = evaluate_ranking([no_gold, no_q], lambda q, d: [], ks=(5,))
    assert res["evaluated"] == 0 and res["skipped"] == 2


def test_breakdown_by_number_of_gold_items():
    one = _ex(["text_0"])
    three = _ex(["text_0", "text_1", "text_2"])
    res = evaluate_ranking([one, three], lambda q, docs: list(range(len(docs))), ks=(1,))
    assert res["by_n_gold"][1]["n"] == 1 and res["by_n_gold"][3]["n"] == 1
    assert res["by_n_gold"][3]["all"][1] == 0


# ---------------------------------------------------------------- sentence-row rendering
from person_a_finqa.retrieval_recall import row_sentence, template_match_rate  # noqa: E402


def test_row_sentence_reproduces_three_real_gold_strings_seen_on_train():
    # the three (gold text, raw row) pairs printed by `retrieval_recall.py --samples` on real data
    h1 = ["", "number of shares ( in thousands )", "weighted average grant date fair value ( per share )"]
    assert row_sentence(h1, ["granted", "607", "18.13"]) == (
        "the granted of number of shares ( in thousands ) is 607 ; "
        "the granted of weighted average grant date fair value ( per share ) is 18.13 ;")
    h2 = ["year", "gallons", "average priceper gallon", "aircraft fuelexpense", "percent of totaloperating expenses"]
    assert row_sentence(h2, ["2018", "4447", "$ 2.23", "$ 9896", "23.6% ( 23.6 % )"]) == (
        "year the 2018 of gallons is 4447 ; the 2018 of average priceper gallon is $ 2.23 ; "
        "the 2018 of aircraft fuelexpense is $ 9896 ; "
        "the 2018 of percent of totaloperating expenses is 23.6% ( 23.6 % ) ;")
    h3 = ["( in millions )", "dec 282013", "dec 292012"]
    assert row_sentence(h3, ["available-for-sale investments", "$ 18086", "$ 14001"]) == (
        "( in millions ) the available-for-sale investments of dec 282013 is $ 18086 ; "
        "the available-for-sale investments of dec 292012 is $ 14001 ;")


def test_sentence_mode_keeps_ids_and_header_row_raw():
    ex = _ex(["table_1"], table=(("", "col a"), ("r1", "5")))
    raw = {d["id"]: d["text"] for d in get_documents(ex, "raw")}
    sen = {d["id"]: d["text"] for d in get_documents(ex, "sentence")}
    assert raw.keys() == sen.keys()
    assert sen["table_0"] == raw["table_0"]                       # header row untouched
    assert sen["table_1"] == "the r1 of col a is 5 ;" and raw["table_1"] == "r1 | 5"


def test_template_match_rate_counts_exact_and_mismatch():
    good = _ex(["table_1"], table=(("", "col a"), ("r1", "5")))
    good["qa"]["gold_inds"]["table_1"] = "the r1 of col a is 5 ;"
    bad = _ex(["table_1"], table=(("", "col a"), ("r1", "5")))
    bad["qa"]["gold_inds"]["table_1"] = "something else entirely"
    total, exact, mism = template_match_rate([good, bad])
    assert (total, exact, len(mism)) == (2, 1, 1)

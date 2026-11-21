"""Run: pytest tests -q   (from repo root)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.answer_matching import parse_answer, match_gold


def test_percent_answer_matches_decimal_gold():
    # the real ETR/2007/page_36.pdf-2 case that finally passed
    r = match_gold("10.1341%", 0.10134)
    assert r["match"] and r["how"] == "percent_as_decimal"


def test_rounded_answer_does_not_match():
    # the real failure: model self-rounded to 1 decimal place
    assert not match_gold("10.1%", 0.10134)["match"]


def test_percent_answer_matches_percent_scaled_gold():
    # const_100-style programs give gold 14.1, not 0.141
    r = match_gold("14.1%", 14.1)
    assert r["match"] and r["how"] == "as_written"


def test_bare_decimal_matches_directly():
    r = match_gold("0.10134", 0.10134)
    assert r["match"] and r["how"] == "as_written"


def test_bare_percent_number_vs_decimal_gold():
    r = match_gold("10.1341", 0.10134)
    assert r["match"] and r["how"] == "bare_percent_as_decimal"


def test_yes_no():
    assert match_gold("yes", "yes")["match"]
    assert match_gold("Yes.", "yes")["match"]
    assert match_gold("NO", "no")["match"]
    assert not match_gold("yes", "no")["match"]


def test_number_vs_yesno_gold_and_reverse():
    assert not match_gold("0.5", "yes")["match"]
    assert not match_gold("yes", 0.5)["match"]


def test_currency_commas_and_scale_word():
    r = match_gold("$1,234.5 million", 1234.5)
    assert r["match"]
    assert r["parsed"]["scale_word"] == "million"


def test_negative_forms():
    assert match_gold("-23.364%", -0.23364)["match"]
    assert match_gold("\u221223.364%", -0.23364)["match"]        # unicode minus
    assert parse_answer("(5.2)")["value"] == -5.2               # accounting negative


def test_unparsed():
    r = match_gold("n/a", 0.5)
    assert not r["match"] and r["how"] == "unparsed"
    assert not match_gold("", 0.5)["match"]
    assert not match_gold(None, 0.5)["match"]


def test_no_false_positive_on_nearby_value():
    assert not match_gold("10.2%", 0.10134)["match"]
    assert not match_gold("0.1014", 0.10134)["match"]


def test_gold_is_not_rounded_official_contract():
    # official: round(pred, 5) == stored gold. A gold with >5 decimals can never match;
    # the previous version rounded gold too and wrongly returned True here.
    assert not match_gold("10.13384%", 0.1013384)["match"]
    assert not match_gold("0.1013384", 0.1013384)["match"]


def test_five_decimal_gold_values_still_match():
    assert match_gold("0.10134", 0.10134)["match"]
    assert match_gold("10.1341%", 0.10134)["match"]

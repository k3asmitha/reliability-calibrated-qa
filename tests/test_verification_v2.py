import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.verification_v2 import (check_facts, decision_consistency, unit_supported,
                                            temporal_supported, program_literals, verify)

EV = {"table_1": "the debt to capital of 2007 is 57.6% ; the debt to capital of 2006 is 52.3% ;",
      "text_0": "revenue was $ 16 million in 2007 ."}
TABLE = [["", "2007", "2006"], ["debt to capital", "57.6%", "52.3%"]]


def fact(entity="debt to capital ratio", value=57.6, unit="percent", time="2007", sid="table_1"):
    return {"entity": entity, "value": value, "unit": unit, "time": time, "source_id": sid}


def test_grounded_facts_pass_all_three_checks():
    r = check_facts([fact(), fact(value=52.3, time="2006")], EV)
    assert r["entity_match"] and r["unit_match"] and r["temporal_match"]


def test_value_not_in_cited_block_fails_entity_match():
    # the AES lesson: right-looking facts that are not actually in the cited evidence
    r = check_facts([fact(value=1.9)], EV)
    assert r["entity_match"] is False


def test_entity_words_must_appear_in_cited_block():
    assert check_facts([fact(entity="operating income")], EV)["entity_match"] is False


def test_unknown_source_and_bracketed_source():
    assert check_facts([fact(sid="table_9")], EV)["entity_match"] is False
    assert check_facts([fact(sid="[table_1]")], EV)["entity_match"] is True


def test_no_facts_means_all_checks_false():
    r = check_facts([], EV)
    assert not (r["entity_match"] or r["unit_match"] or r["temporal_match"])


def test_unit_cues():
    assert unit_supported("percent", "x is 57.6% ;")
    assert not unit_supported("percent", "revenue was $ 16 million")
    assert unit_supported("usd millions", "( in millions ) the net sales of 2007 is 5 ;")   # caption implies $
    assert unit_supported("", "anything")


def test_temporal_rules():
    assert temporal_supported("2013", "dec 282013 is 5")        # substring on purpose
    assert not temporal_supported("2005", "the 2007 value")
    assert temporal_supported("", "x") and temporal_supported("N/A", "x")


def test_decision_consistent_program_and_answer():
    ok, d = decision_consistency("subtract(57.6, 52.3), divide(#0, 52.3)", "10.1337%",
                                 [fact(), fact(value=52.3, time="2006")], TABLE)
    assert ok and d["program_valid"] and d["operands_grounded"] and d["answer_consistent"]


def test_decision_fails_when_answer_disagrees_with_own_program():
    # the very first real failure: answer 8.3% while the program yields 10.13%
    ok, d = decision_consistency("subtract(57.6, 52.3), divide(#0, 52.3)", "8.3%",
                                 [fact(), fact(value=52.3, time="2006")], TABLE)
    assert not ok and d["program_valid"] and not d["answer_consistent"]


def test_decision_fails_for_invalid_or_empty_program():
    assert decision_consistency("not a program", "1", [fact()], TABLE)[0] is False
    assert decision_consistency("", "1", [fact()], TABLE)[0] is False


def test_decision_fails_when_program_uses_number_not_in_facts():
    ok, d = decision_consistency("subtract(57.6, 99), divide(#0, 99)", "0.1", [fact()], TABLE)
    assert not d["operands_grounded"] and not ok


def test_yes_no_program():
    f = [fact(value=296, sid="text_0"), fact(value=89, sid="text_0")]
    assert decision_consistency("greater(296, 89)", "yes", f, TABLE)[0] is True
    assert decision_consistency("greater(296, 89)", "no", f, TABLE)[0] is False


def test_table_operation_uses_row_label_and_skips_literal_grounding():
    ok, d = decision_consistency("table_average(debt to capital, none)", "54.95%", [fact()], TABLE)
    assert d["program_valid"], d
    assert ok


def test_program_literals():
    assert program_literals("subtract(57.6, 52.3), divide(#0, const_100)") == [57.6, 52.3]
    assert program_literals("table_max(row, none)") == []


def test_verify_bundles_four_booleans_without_nli():
    v, diag = verify([fact(), fact(value=52.3, time="2006")], "subtract(57.6, 52.3), divide(#0, 52.3)",
                     "10.1337%", EV, TABLE)
    assert set(v) == {"entity_match", "unit_match", "temporal_match", "decision_match"}
    assert all(v.values()) and "facts" in diag and "decision" in diag


# ---------------------------------------------------------------- v2: signs, coercion, canonical programs, const_
from person_a_finqa.verification_v2 import (coerce_number, normalize_program, signed_numbers_in,  # noqa: E402
                                            value_supported, value_magnitude_supported)


def test_wrong_sign_fact_is_rejected_and_reported_as_magnitude_only():
    # review item B: evidence says -25; a fact recorded as +25 used to pass
    block = {"text_0": "the change in revenue of 2007 is -25 ;"}
    pos = check_facts([fact(entity="change in revenue", value=25, unit="", time="2007", sid="text_0")], block)
    neg = check_facts([fact(entity="change in revenue", value=-25, unit="", time="2007", sid="text_0")], block)
    assert pos["entity_match"] is False and pos["per_fact"][0]["value_magnitude_only"] is True
    assert neg["entity_match"] is True


def test_signed_numbers_minus_parentheses_and_the_cases_that_must_stay_positive():
    assert signed_numbers_in("is -25 ;") == [-25.0]
    assert signed_numbers_in("is $-25 ;") == [-25.0]
    assert signed_numbers_in("is ( 25 ) ;") == [-25.0]               # accounting negative
    assert signed_numbers_in("is $ ( 5.2 ) ;") == [-5.2]
    assert signed_numbers_in("from 2006 - 2007") == [2006.0, 2007.0]  # spaced hyphen = range
    assert signed_numbers_in("ages 5-15") == [5.0, 15.0]               # hyphen after a digit
    assert signed_numbers_in("23.6% ( 23.6 % )") == [23.6, 23.6]       # duplicated parenthetical
    assert signed_numbers_in("is -1 ( 1 ) ;") == [-1.0, 1.0]
    assert signed_numbers_in("december 31 ( 2006 )") == [31.0, 2006.0]  # parenthesised year


def test_value_supported_is_signed_but_magnitude_helper_is_not():
    assert value_supported(-5.2, "is ( 5.2 ) ;") and not value_supported(5.2, "is ( 5.2 ) ;")
    assert value_magnitude_supported(5.2, "is ( 5.2 ) ;")


def test_coerce_number():
    assert coerce_number("27.4") == 27.4 and coerce_number("$1,234.5") == 1234.5
    assert coerce_number("12.5%") == 12.5 and coerce_number("(5.2)") == -5.2 and coerce_number("-3") == -3.0
    assert coerce_number(7) == 7.0
    assert coerce_number("n/a") is None and coerce_number(None) is None and coerce_number(True) is None


def test_numeric_string_fact_value_is_now_checked_not_rejected():
    r = check_facts([fact(value="57.6")], EV)               # the panel's 'fact_value_not_numeric' cases
    assert r["entity_match"] is True


def test_dsl_constant_listed_as_a_fact_is_ignored_not_penalised():
    r = check_facts([fact(), {"entity": "100", "value": 100, "unit": "", "time": "", "source_id": "const_100"}], EV)
    assert r["entity_match"] and len(r["per_fact"]) == 1


def test_normalize_program_fixes_spacing_and_one_arg_table_ops():
    # strings copied from the panel sidecar
    assert normalize_program("subtract(52.4,32.1), divide(#0,32.1), multiply(#1,const_100)") == \
        "subtract(52.4, 32.1), divide(#0, 32.1), multiply(#1, const_100)"
    assert normalize_program("divide(160,345),multiply(#0,const_100)") == "divide(160, 345), multiply(#0, const_100)"
    assert normalize_program("table_average(operating margin)") == "table_average(operating margin, none)"
    assert normalize_program("add(add(1, 2), 3)") == "add(1, 2), add(#0, 3)"   # nesting is flattened (meaning-preserving)
    assert normalize_program("") is None and normalize_program("sum all the things") is None


def test_panel_programs_that_were_only_badly_spaced_now_execute_and_pass():
    f = [fact(value=1194, sid="table_1"), fact(value=1196, sid="table_1")]
    ok, d = decision_consistency("subtract(1194,1196),add(1194,#0)", "1192", f, TABLE)   # SLB/2009 from the panel
    assert d["program_valid"] and d["executed"] == 1192.0 and ok
    f2 = [fact(value=86.53), fact(value=66.42)]
    assert decision_consistency("subtract(86.53,66.42)", "20.11", f2, TABLE)[0] is True  # MRO/2007


def test_const_prefix_on_ordinary_numbers_no_longer_bypasses_grounding():
    # ABMD from the panel: 'const_67.2' executes, but 67.2 must still be a fact
    assert program_literals("subtract(const_67.2, const_39.8)") == [67.2, 39.8]
    ok, d = decision_consistency("subtract(const_67.2, const_39.8)", "27.4", [fact(value=1.0)], TABLE)
    assert d["program_valid"] and not d["operands_grounded"] and not ok
    ok2, _ = decision_consistency("subtract(const_67.2, const_39.8)", "27.4",
                                  [fact(value=67.2), fact(value=39.8)], TABLE)
    assert ok2 is True


def test_standard_constants_still_need_no_fact():
    assert program_literals("divide(#0, const_100), multiply(#1, const_3)") == []
    assert program_literals("subtract(5, const_m1)") == [5.0]


def test_operand_sign_must_match_fact_sign():
    ok, d = decision_consistency("subtract(-5, 3)", "-8", [fact(value=5), fact(value=3)], TABLE)
    assert not d["operands_grounded"] and not ok


def test_scale_word_may_come_from_another_shown_block_but_percent_may_not():
    row_block = "the balance of pension adjustments is -1137 ( 1137 ) ;"          # no scale in the cited row
    caption_block = "( in thousands ) the table below lists balances ;"          # table caption elsewhere
    ctx = row_block + " " + caption_block
    assert not unit_supported("thousands", row_block)                            # old behaviour: false negative
    assert unit_supported("thousands", row_block, ctx)
    assert not unit_supported("percent", row_block, ctx + " 12.5%")              # % must be in the cited block


def test_check_facts_uses_all_shown_blocks_for_scale():
    ev = {"table_1": "the net sales of 2007 is 385 ;", "text_0": "amounts are in thousands of dollars ."}
    r = check_facts([fact(entity="net sales", value=385, unit="thousands", time="2007", sid="table_1")], ev)
    assert r["unit_match"] is True

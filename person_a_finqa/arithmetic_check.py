"""
Person A. Wraps the vendored official FinQA eval logic to produce the
`verification.decision_match` field in schema_v2.

Do NOT invent a tolerance. The official evaluator has none — see
reference/finqa_official/evaluate.py and docs/null_resolution_log.md row 5.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "reference" / "finqa_official"))
from evaluate import eval_program, program_tokenization  # noqa: E402


def decision_match(predicted_program: list, table: list, gold_exe_ans) -> dict:
    """
    predicted_program: list of tokens, e.g. ["divide(", "120", "100", ")", "EOF"]
                        (already tokenized — use program_tokenization() on a
                        comma-joined string if you have raw text instead)
    table: the example's original `table` field (list of rows, row[0] = label)
    gold_exe_ans: the example's qa.exe_ans field (from the dataset, untouched)

    Returns dict matching the verification.decision_match schema field plus
    diagnostics — log the diagnostics too, don't just keep the bool.
    """
    invalid_flag, pred_res = eval_program(predicted_program, table)

    if invalid_flag:
        return {"decision_match": False, "predicted_value": "n/a",
                "gold_value": gold_exe_ans, "reason": "program_invalid_or_unexecutable"}

    is_match = (pred_res == gold_exe_ans)
    return {"decision_match": is_match, "predicted_value": pred_res,
            "gold_value": gold_exe_ans, "reason": "exact_match_round5" if is_match else "value_mismatch"}


def verify_gold_program_self_consistency(gold_program_str: str, table: list, gold_exe_ans) -> bool:
    """
    Sanity check: running the GOLD program through eval_program should always
    reproduce gold_exe_ans exactly. Run this on your first 10 examples in
    Week 1 — if it ever fails, you've misread the schema (table row-label
    matching is the usual culprit), not found a bug in FinQA.
    """
    gold_program = program_tokenization(gold_program_str)
    invalid_flag, res = eval_program(gold_program, table)
    if invalid_flag:
        print(f"  [FAIL] gold program did not execute: {gold_program_str}")
        return False
    if res != gold_exe_ans:
        print(f"  [FAIL] gold program executed to {res}, expected {gold_exe_ans}")
        return False
    return True

"""
Step 2 of testing Section 0.5: ONE real Cohere call against ONE real FinQA
example, full loop — load example, build context, extract, normalize
answer, compare to gold using the OFFICIAL decision_match rule (exact match
after round(pred, 5) — see docs/null_resolution_log.md row 5).

This costs exactly 1 call against your 1,000/month budget. Check
llm/.cohere_call_budget.json after running to confirm it shows calls: 1
(or however many you've run total).

Run from repo root:
    COHERE_API_KEY=your_key python person_a_finqa/test_real_extraction.py
"""
import json
import os
import sys
from pathlib import Path
from unittest import result


sys.path.insert(0, str(Path(__file__).parent.parent))
from llm.extraction import extract  # noqa: E402
from person_a_finqa.answer_matching import match_gold

DATA_PATH = Path(__file__).parent.parent / "data" / "finqa" / "train.json"

# Default: the divide example already confirmed passing. Override via CLI:
#   python person_a_finqa/test_real_extraction.py "AES/2001/page_43.pdf-1"
TARGET_ID = sys.argv[1] if len(sys.argv) > 1 else "ETR/2007/page_36.pdf-2"


def render_context(example: dict) -> str:
    """
    Simple, readable rendering of table + surrounding text. This is NOT
    your real retrieval module (that's still blocked on C) — it's a
    hand-built context just to test extraction.py works end to end.
    """
    parts = []
    if example.get("pre_text"):
        parts.append(" ".join(example["pre_text"]))
    if example.get("table"):
        parts.append("TABLE:")
        for row in example["table"]:
            parts.append(" | ".join(str(c) for c in row))
    if example.get("post_text"):
        parts.append(" ".join(example["post_text"]))
    return "\n".join(parts)


# def normalize_answer(raw_answer: str):
#     """
#     THIS is the normalization layer flagged as your highest-leverage bug
#     source earlier (divide is 71% of all ops -> most answers are ratios).
#     '20%' must become 0.2 to compare against gold_exe_ans, which is always
#     a plain decimal, never a percentage string.
#     """
#     s = raw_answer.strip()
#     if s.endswith("%"):
#         try:
#             return float(s[:-1]) / 100.0
#         except ValueError:
#             return None
#     try:
#         return float(s.replace(",", ""))
#     except ValueError:
#         if s.lower() in ("yes", "no"):
#             return s.lower()
#         return None


def main():
    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    example = next((ex for ex in data if ex["id"] == TARGET_ID), None)
    if example is None:
        print(f"Couldn't find {TARGET_ID} in train.json — pick a different id.")
        sys.exit(1)

    question = example["qa"]["question"]
    gold_exe_ans = example["qa"]["exe_ans"]
    context = render_context(example)

    print(f"ID: {TARGET_ID}")
    print(f"Question: {question}")
    print(f"Gold exe_ans: {gold_exe_ans}")
    print(f"\nContext being sent ({len(context)} chars):")
    print(context[:500] + ("..." if len(context) > 500 else ""))

    print("\n--- Calling Cohere (real call, costs 1 against monthly budget) ---")
    result = extract(question, context, dry_run=False, cache_key=TARGET_ID)

    print("\nRAW RESULT:")
    print(json.dumps(result, indent=2, default=str))

    if result.get("alignment_failed"):
      print("\n[FAIL] Answer-span logprob alignment failed.")
      print("Alignment reason:", result.get("alignment_reason"))
      print("Raw text:", result.get("raw_text"))
      return

    if not result.get("answer"):
       print("\n[FAIL] No answer returned.")
       return

    match_result = match_gold(result["answer"], gold_exe_ans)

    print("\n--- Evaluation ---")
    print("Predicted answer:", result["answer"])
    print("Gold answer:", gold_exe_ans)
    print("Matcher result:", match_result["match"])
    print("Matching method:", match_result["how"])
    print("Raw confidence:", result.get("raw_confidence"))
    print("From cache:", result.get("from_cache"))
    print("Alignment reason:", result.get("alignment_reason"))


if __name__ == "__main__":
    main()
"""
One-call FinQA -> Cohere integration test.

Purpose:
    - Load one real FinQA example from train.json.
    - Use the actual table from the dataset.
    - Build model-readable context.
    - Make EXACTLY ONE Cohere API call through llm.extraction.extract().
    - Print the model result alongside the official gold answer.

This is an integration test, NOT the final research evaluation.

Run from the repository root:

    python experiments/llm_capability/test_one_finqa_call.py
"""

import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "finqa" / "train.json"

# Allow importing:
#     from llm.extraction import extract
sys.path.insert(0, str(ROOT))

from llm.extraction import extract  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# This is the first example selected by inspect_dsl.py with SEED=42.
TARGET_ID = "ETR/2007/page_36.pdf-2"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_table(table):
    """
    Convert FinQA's table representation into readable plain text.

    FinQA tables are typically:
        [
            ["Header1", "Header2", ...],
            ["row label", "value", ...],
            ...
        ]

    We deliberately avoid adding another dependency such as pandas/tabulate.
    """

    if not table:
        return "[No table provided]"

    lines = []

    header = table[0]
    lines.append(" | ".join(str(cell) for cell in header))
    lines.append("-" * 80)

    for row in table[1:]:
        lines.append(" | ".join(str(cell) for cell in row))

    return "\n".join(lines)


def find_example(data, target_id):
    """Find one FinQA example by its exact dataset ID."""

    for ex in data:
        if ex.get("id") == target_id:
            return ex

    raise RuntimeError(
        f"Could not find target example with id={target_id!r}"
    )


def build_context(example):
    """
    Build the context sent to the LLM.

    We include:
      - table
      - pre_text
      - post_text

    The gold program and gold answer are intentionally NOT included.
    """

    table = example.get("table", [])
    pre_text = example.get("pre_text", [])
    post_text = example.get("post_text", [])

    parts = []

    parts.append("TABLE:")
    parts.append(format_table(table))

    if pre_text:
        parts.append("\nPRE-TEXT:")
        for paragraph in pre_text:
            parts.append(str(paragraph))

    if post_text:
        parts.append("\nPOST-TEXT:")
        for paragraph in post_text:
            parts.append(str(paragraph))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Expected FinQA data at:\n{DATA_PATH}\n"
            "Make sure train.json is in data/finqa/"
        )

    # ---------------------------------------------------------------
    # Load dataset
    # ---------------------------------------------------------------

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} examples from train.json")

    # ---------------------------------------------------------------
    # Select exact Example 1
    # ---------------------------------------------------------------

    ex = find_example(data, TARGET_ID)

    qa = ex["qa"]

    question = qa["question"]
    gold_program = qa["program"]
    gold_answer = qa["exe_ans"]

    context = build_context(ex)

    # ---------------------------------------------------------------
    # Print what we are testing
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("ONE-CALL FINQA / COHERE TEST")
    print("=" * 80)

    print(f"\nExample ID:")
    print(ex["id"])

    print("\nQUESTION:")
    print(question)

    print("\nACTUAL FINQA TABLE + CONTEXT SENT TO MODEL:")
    print("-" * 80)
    print(context)

    print("\nGOLD PROGRAM:")
    print(gold_program)

    print("\nGOLD EXECUTED ANSWER:")
    print(gold_answer)

    print("\n" + "=" * 80)
    print("MAKING EXACTLY ONE COHERE CALL...")
    print("=" * 80)

    # ---------------------------------------------------------------
    # EXACTLY ONE real API call
    # ---------------------------------------------------------------

    result = extract(
        question=question,
        context=context,
        dry_run=False,
    )

    # ---------------------------------------------------------------
    # Print model result
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("MODEL RESULT")
    print("=" * 80)

    print("\nPredicted answer:")
    print(result.get("answer"))

    print("\nEvidence:")
    print(result.get("evidence"))

    print("\nReasoning:")
    print(result.get("reasoning"))

    print("\nRaw confidence:")
    print(result.get("raw_confidence"))

    print("\nConfidence method:")
    print(result.get("confidence_method"))

    print("\nAlignment failed:")
    print(result.get("alignment_failed"))

    print("\nDry run:")
    print(result.get("dry_run", False))

    if result.get("raw_text") is not None:
        print("\nRaw model text:")
        print(result["raw_text"])

    # ---------------------------------------------------------------
    # Basic comparison
    # ---------------------------------------------------------------

    predicted = str(result.get("answer", "")).strip()
    gold = str(gold_answer).strip()

    print("\n" + "=" * 80)
    print("BASIC ANSWER CHECK")
    print("=" * 80)

    print(f"Gold answer:      {gold}")
    print(f"Predicted answer: {predicted}")

    if predicted == gold:
        print("\n[PASS] Model answer exactly matches the gold answer.")
    else:
        print("\n[NOT EXACT] Model answer does not exactly match gold.")
        print("This is not automatically a pipeline failure;")
        print("we need to inspect the predicted value and reasoning.")

    print("\n" + "=" * 80)
    print("IMPORTANT")
    print("=" * 80)
    print(
        "This was one real Cohere call. The result is an integration test, "
        "not a final accuracy/confidence evaluation."
    )


if __name__ == "__main__":
    main()
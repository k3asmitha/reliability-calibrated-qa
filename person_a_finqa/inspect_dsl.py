"""
Person A, Week 1 deliverable: inspect 10 gold DSL programs.

Run from the repo root, after you've placed train.json at
data/finqa/train.json (matches your download):

    python person_a_finqa/inspect_dsl.py

What this does, for 10 examples:
  1. Prints the question, the gold program (raw + tokenized), and gold exe_ans
  2. Re-executes the gold program through the OFFICIAL eval_program() and
     checks it reproduces gold exe_ans exactly — this is your real "do I
     understand the schema" test, not just eyeballing the program text
  3. Reports which op types appear, so you know what your verification
     logic actually needs to handle (don't build for ops you never see)
"""
import json
import random
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "reference" / "finqa_official"))
from evaluate import eval_program, program_tokenization  # noqa: E402

DATA_PATH = Path(__file__).parent.parent / "data" / "finqa" / "train.json"
N_SAMPLES = 10
SEED = 42


def main():
    if not DATA_PATH.exists():
        print(f"Expected data at {DATA_PATH} — put train.json there and re-run.")
        sys.exit(1)

    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} examples from train.json\n")

    random.seed(SEED)
    sample = random.sample(data, min(N_SAMPLES, len(data)))

    op_counter = Counter()
    n_pass = 0

    for i, ex in enumerate(sample):
        qa = ex["qa"]
        question = qa["question"]
        program_str = qa["program"]
        gold_ans = qa["exe_ans"]
        table = ex["table"]

        program_tokens = program_tokenization(program_str)
        ops_used = [t.strip("(") for t in program_tokens if t.endswith("(")]
        op_counter.update(ops_used)

        print(f"--- Example {i+1} (id={ex['id']}) ---")
        print(f"Q: {question}")
        print(f"Gold program (raw): {program_str}")
        print(f"Gold program (tokenized): {program_tokens}")
        print(f"Gold exe_ans: {gold_ans}")

        invalid_flag, computed = eval_program(program_tokens, table)
        if invalid_flag:
            print(f"  [FAIL] program did not execute cleanly")
        elif computed == gold_ans:
            print(f"  [PASS] re-executed program == gold_ans ({computed})")
            n_pass += 1
        else:
            print(f"  [MISMATCH] re-executed to {computed}, gold says {gold_ans}")
        print()

    print("=" * 50)
    print(f"Self-consistency: {n_pass}/{len(sample)} gold programs reproduced exactly")
    print(f"Op types seen in this sample: {dict(op_counter)}")
    print("\nIf self-consistency isn't 10/10, don't assume a dataset bug —")
    print("re-check table row-label matching and #N reference chaining first.")


if __name__ == "__main__":
    main()

"""
Person A. Run this ONCE against the full train.json to know what you're
actually building for, not just what a 10-sample glance showed you.
Also flags any gold program that does NOT self-consistency-check — if that
count isn't 0, note it in docs/null_resolution_log.md before Week 2, don't
just ignore it.
"""
import json
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "reference" / "finqa_official"))
from evaluate import eval_program, program_tokenization  # noqa: E402

DATA_PATH = Path(__file__).parent.parent / "data" / "finqa" / "train.json"


def main():
    with open(DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    op_counter = Counter()
    n_fail = 0
    fail_ids = []

    for ex in data:
        qa = ex["qa"]
        program_tokens = program_tokenization(qa["program"])
        ops = [t.strip("(") for t in program_tokens if t.endswith("(")]
        op_counter.update(ops)

        invalid_flag, computed = eval_program(program_tokens, ex["table"])
        if invalid_flag or computed != qa["exe_ans"]:
            n_fail += 1
            fail_ids.append(ex["id"])

    total = len(data)
    print(f"Total examples: {total}")
    print(f"Gold self-consistency failures: {n_fail} ({100*n_fail/total:.2f}%)")
    if fail_ids[:5]:
        print(f"First few failing ids: {fail_ids[:5]}")
    print("\nOp frequency (examples using each op at least once):")
    for op, count in op_counter.most_common():
        print(f"  {op}: {count} ({100*count/total:.1f}%)")

    table_ops = sum(c for op, c in op_counter.items() if op.startswith("table"))
    print(f"\nExamples touching a table_* op: ~{table_ops} occurrences")
    print("If this is non-trivial (it will be), your verification_rules.py")
    print("MUST handle table row-label matching, not just numeric args.")


if __name__ == "__main__":
    main()
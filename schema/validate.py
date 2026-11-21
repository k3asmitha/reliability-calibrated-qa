"""
Schema validation for logged examples. Owner: Person C.
A and B call this on every example before it counts as "schema-valid" in any
weekly deliverable (Week 3's 50-example self-check, Week 4's full run, etc).

Usage:
    python schema/validate.py path/to/examples.jsonl
"""
import json
import sys
from pathlib import Path
from jsonschema import validate, ValidationError

SCHEMA_PATH = Path(__file__).parent / "schema_v2.json"


def load_schema():
    return json.loads(SCHEMA_PATH.read_text())


def validate_file(jsonl_path: str) -> dict:
    schema = load_schema()
    total = 0
    failures = []
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                example = json.loads(line)
                validate(instance=example, schema=schema)
            except (json.JSONDecodeError, ValidationError) as e:
                failures.append((i, str(e)[:200]))
    n_ok = total - len(failures)
    pct = 100 * n_ok / total if total else 0
    print(f"{n_ok}/{total} examples schema-valid ({pct:.1f}%)")
    if failures:
        print("First 10 failures:")
        for i, msg in failures[:10]:
            print(f"  line {i}: {msg}")
    return {"total": total, "valid": n_ok, "pct_valid": pct, "failures": failures}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python schema/validate.py path/to/examples.jsonl")
        sys.exit(1)
    validate_file(sys.argv[1])

"""
Person A. Run on train.json (no API calls):   python person_a_finqa/scan_dsl_constants.py

Data-first answer to: which `const_*` tokens does FinQA's DSL actually use, and how many steps do programs have?
verification_v2.SAFE_CONSTS is currently a PROVISIONAL guess; paste this output back and it gets replaced by the
real list. Also reports gold programs the canonical re-spacing in verification_v2.normalize_program would reject,
which should be ~0 (a non-zero count means the normaliser is stricter than the dataset's own format).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.verification_v2 import SAFE_CONSTS, normalize_program  # noqa: E402

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "finqa" / "train.json"


def main():
    data = json.load(open(DATA_PATH, encoding="utf-8"))
    consts, steps, rejected = Counter(), Counter(), []
    for ex in data:
        prog = ex["qa"]["program"]
        consts.update(t[len("const_"):] for t in re.findall(r"const_[^,)\s]+", prog))
        steps[len(re.findall(r"[a-z_]+\(", prog))] += 1
        if normalize_program(prog) is None and len(rejected) < 5:
            rejected.append((ex["id"], prog))
    total = len(data)
    print(f"programs: {total}")
    print("\nconst_* tokens used in GOLD programs (count):")
    for name, c in consts.most_common():
        flag = "" if name in SAFE_CONSTS else "   <-- NOT in current SAFE_CONSTS"
        print(f"  const_{name:<12s} {c:5d}{flag}")
    print("\nsteps per program:", dict(sorted(steps.items())))
    missing_from_data = sorted(SAFE_CONSTS - set(consts), key=lambda x: (len(x), x))
    print(f"\nin SAFE_CONSTS but never used by gold programs: {missing_from_data}")
    print(f"\nnormalize_program rejects {len(rejected)}+ gold programs (should be 0):")
    for r in rejected:
        print("   ", r)


if __name__ == "__main__":
    if not DATA_PATH.exists():
        sys.exit(f"missing {DATA_PATH}")
    main()

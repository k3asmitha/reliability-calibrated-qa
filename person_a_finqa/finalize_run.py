"""
Person A. Everything that happens AFTER the paid LLM calls, in one command (no API calls):

    python person_a_finqa/finalize_run.py --nli-module <module> --nli-func <function> data/runs/<train_prefix> data/runs/<dev_prefix>

For each prefix: add NLI scores (skips rows that already have one) -> analyze_run -> error_taxonomy ->
export_for_calibration (writes <prefix>.calibration.csv and <prefix>.exclusions.txt).
Safe to re-run. Person C only needs the .calibration.csv files.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\n$ python {script} {' '.join(args)}")
    r = subprocess.run([sys.executable, str(HERE / script), *args])
    if r.returncode:
        sys.exit(f"{script} failed (exit {r.returncode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--nli-module", required=True)
    ap.add_argument("--nli-func", required=True)
    a = ap.parse_args()
    for p in a.prefixes:
        run("add_nli.py", p, "--nli-module", a.nli_module, "--nli-func", a.nli_func)
        run("analyze_run.py", p)
        run("error_taxonomy.py", p)
        run("export_for_calibration.py", p)


if __name__ == "__main__":
    main()

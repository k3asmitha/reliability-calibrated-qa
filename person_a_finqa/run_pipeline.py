"""
Person A. Run the FinQA pipeline on TRAIN examples with a chosen LLM provider and print a summary.
(Never point this at dev/test while the prompt is still being tuned: prompt panels use train only.)

  Free format/prompt check (no Cohere calls; no logprobs, so confidence is withheld):
      python person_a_finqa/run_pipeline.py --provider groq --n 12 --seed 5
  Wiring check, no API at all:
      python person_a_finqa/run_pipeline.py --provider dry --n 5
  Real run (spends Cohere calls; reruns of the same examples + prompt are served from cache for free):
      python person_a_finqa/run_pipeline.py --provider cohere --n 10 --seed 5 --spend
  Specific examples (e.g. the 10 hand-picked ones):
      python person_a_finqa/run_pipeline.py --provider cohere --spend --ids "ETR/2007/page_36.pdf-2,AES/2001/page_43.pdf-1"

Outputs go to data/runs/<name>.records.jsonl (complete examples only) and .sidecar.jsonl (every example).
Runs resume: examples already in the sidecar are skipped.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from person_a_finqa import pipeline as pl  # noqa: E402
from person_a_finqa.sampling import stratified_sample  # noqa: E402


def make_llm_fn(provider, model, max_tokens=4000):
    from llm import extraction as ex
    if provider == "dry":
        return lambda q, ev, key: ex.extract_v2(q, ev, dry_run=True)
    if provider == "cohere":
        return lambda q, ev, key: ex.extract_v2(q, ev, cache_key=key)
    if provider == "groq":
        try:
            from groq import Groq
        except ImportError:
            sys.exit("pip install groq")
        if not os.environ.get("GROQ_API_KEY"):
            sys.exit("set GROQ_API_KEY")
        client = Groq(api_key=os.environ["GROQ_API_KEY"])
        try:
            client.models.list()                          # free preflight: fail fast on a bad key
        except Exception as exc:
            sys.exit(f"Groq rejected the key before any example ran: {exc}\n"
                     "Copy a fresh key from console.groq.com/keys (the placeholder text 'your_key' is not a key), "
                     "then: $env:GROQ_API_KEY=\"gsk_...\"")

        def fn(question, evidence, key):
            time.sleep(2.2)                                   # free tier: stay under ~30 requests/minute
            resp = client.chat.completions.create(
                model=model, temperature=0, max_tokens=max_tokens, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": ex.SYSTEM_PROMPT_V2},
                          {"role": "user", "content": ex.build_user_message_v2(evidence, question)}])
            text = resp.choices[0].message.content or ""
            fake = SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(type="text", text=text)]),
                                   logprobs=[])               # Groq has no logprobs: confidence is withheld
            return {**ex.process_response(fake, ex.REQUIRED_V2), "from_cache": False}
        return fn
    sys.exit(f"unknown provider {provider}")


def output_prefix(root, provider, split, full_n, seed, k):
    """Split is part of the name so train/dev/test outputs can never mix in one file."""
    return str(Path(root) / "data" / "runs" / f"{provider}_{split}_n{full_n}_seed{seed}_k{k}")


def check_test_guard(split, prefix, marker_path, final_test_flag):
    """
    Enforces 'test sets touched exactly once' (locked doc, section 4). A test run needs --final-test, and once one has
    started, only that SAME output prefix may be (re)used, so an interrupted run can resume but a second, different
    test run (different k, seed, prompt...) is refused.
    """
    if split != "test":
        return
    marker = Path(marker_path)
    if not final_test_flag:
        raise SystemExit("Refusing to touch test.json without --final-test. The test split may be run exactly once, "
                         "after the calibrator and tau are frozen.")
    if marker.exists():
        started = marker.read_text().strip()
        if started != prefix:
            raise SystemExit(f"A test run was already started with output {started!r}. Re-running the test split with "
                             f"a different configuration is not allowed; resume the original instead.")
    else:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(prefix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["dry", "groq", "cohere"], required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--k", type=int, default=15, help="evidence blocks shown to the LLM (top-k by BM25)")
    ap.add_argument("--tokenizer", choices=["whitespace", "regex"], default="regex")
    ap.add_argument("--model", default="openai/gpt-oss-120b", help="Groq model id")
    ap.add_argument("--max-tokens", type=int, default=4000,
                    help="Groq completion budget; reasoning models spend tokens before the JSON (2 panel errors)")
    ap.add_argument("--ids", default="", help="comma-separated example ids (overrides --n/--seed)")
    ap.add_argument("--limit", type=int, default=0,
                    help="run only this many examples, drawn at random from the --n/--seed sample. Output files are "
                         "named by the FULL sample size, so a later bigger run resumes the same files and the cache "
                         "serves everything already paid for")
    ap.add_argument("--out", default="")
    ap.add_argument("--spend", action="store_true", help="required for --provider cohere")
    ap.add_argument("--final-test", action="store_true", help="required to run test.json (once only)")
    ap.add_argument("--data", default=str(ROOT / "data" / "finqa" / "train.json"))
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        by_id = {e["id"]: e for e in data}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            sys.exit(f"ids not found in {args.data}: {missing}")
        examples = [by_id[i] for i in wanted]
    else:
        examples, _ = stratified_sample(data, args.n, seed=args.seed)

    full_n = len(examples)
    if args.limit and args.limit < full_n:
        examples = random.Random(args.seed + 1).sample(examples, args.limit)

    if args.provider == "cohere":
        from llm.call_budget import remaining
        if not args.spend:
            sys.exit(f"--provider cohere spends up to {len(examples)} calls "
                     f"({remaining()} left this month). Re-run with --spend to confirm.")
        print(f"[cohere] up to {len(examples)} calls; {remaining()} remaining before this run")

    split = Path(args.data).stem                       # train / dev / test
    out = args.out or output_prefix(ROOT, args.provider, split, full_n, args.seed, args.k)
    if split == "test" and args.limit:
        sys.exit("--limit is not allowed on the test split")
    check_test_guard(split, out, ROOT / "data" / "runs" / ".test_run_started", args.final_test)
    sidecars = pl.run_many(examples, make_llm_fn(args.provider, args.model, args.max_tokens), out, k=args.k,
                           tokenizer=args.tokenizer)
    for s in sidecars:
        if s["status"] == "error":
            print(f"ERR  {s['id']}: {s['error']}")
        else:
            print(f"{s['status']:10s} correct={s['is_correct']!s:5s} ans={s['answer'][:18]!r:22s} "
                  f"verif={ {k: int(v) for k, v in s['verification'].items() if v is not None} } {s['id']}")
    print("\n" + pl.summarize(sidecars))
    print(f"\nwrote {out}.records.jsonl / .sidecar.jsonl")


if __name__ == "__main__":
    main()

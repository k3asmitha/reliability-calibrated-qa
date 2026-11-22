"""
Person A. FREE, OFFLINE diagnosis of extraction failures. Makes no API calls and spends no budget.

    python person_a_finqa/diagnose_extraction.py                       # reads data/cache/cohere_responses.jsonl
    python person_a_finqa/diagnose_extraction.py --sidecar data/runs/<prefix>.sidecar.jsonl

For every cached Cohere response it answers the five Issue-1 questions:
  truncated?          finish_reason (or, for old cache lines with none stored, 'ends without }' = suspected)
  invalid JSON?       does ANY complete JSON object exist in the text
  unexpected format?  did prose / a code fence come BEFORE the JSON (first char is not '{')
  parser too strict?  would the old parser (json.loads / first-'{'-to-last-'}') have succeeded vs the new one
  too long?           response length in characters and tokens (items), vs the max_tokens it was run with
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from llm import extraction as ex  # noqa: E402


def old_parser_ok(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a != -1 and b > a:
            try:
                json.loads(text[a:b + 1])
                return True
            except json.JSONDecodeError:
                return False
        return False


def diagnose_cache(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        text = rec.get("text", "")
        try:
            ex._parse_json(text, ex.REQUIRED_V2)
            new_ok = True
        except ValueError:
            new_ok = False
        rows.append({
            "id": rec["key"].split("|")[0],
            "chars": len(text), "tokens": len(rec.get("items", [])),
            "finish_reason": rec.get("finish_reason", "not stored"),
            "starts_with_json": text.lstrip().startswith("{"),
            "ends_with_brace": text.rstrip().endswith("}"),
            "old_parser_ok": old_parser_ok(text), "new_parser_ok": new_ok,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ex.CACHE_PATH))
    ap.add_argument("--sidecar", default="")
    a = ap.parse_args()

    rows = diagnose_cache(a.cache)
    print(f"{len(rows)} cached responses in {a.cache}\n")
    print(f"{'id':32s} {'chars':>6s} {'tokens':>6s}  json-first  ends-}}  old-parser  new-parser  finish_reason")
    for r in rows:
        print(f"{r['id']:32s} {r['chars']:6d} {r['tokens']:6d}  {str(r['starts_with_json']):10s}  "
              f"{str(r['ends_with_brace']):6s}  {str(r['old_parser_ok']):10s}  {str(r['new_parser_ok']):10s}  "
              f"{r['finish_reason']}")
    n = len(rows) or 1
    print(f"\nprose/other text BEFORE the JSON : {sum(not r['starts_with_json'] for r in rows)}/{len(rows)}")
    print(f"stopped without a closing '}}'    : {sum(not r['ends_with_brace'] for r in rows)}/{len(rows)}  (= cut off)")
    print(f"parseable, old parser            : {sum(r['old_parser_ok'] for r in rows)}/{len(rows)}")
    print(f"parseable, new parser            : {sum(r['new_parser_ok'] for r in rows)}/{len(rows)}")
    print(f"median tokens used               : {sorted(r['tokens'] for r in rows)[len(rows) // 2]}   "
          f"(current MAX_OUTPUT_TOKENS = {ex.MAX_OUTPUT_TOKENS})")
    if a.sidecar:
        side = {}
        for line in Path(a.sidecar).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                side[r["id"]] = r
        from collections import Counter
        print("\nsidecar alignment reasons :", dict(Counter(str(r.get("alignment_reason")) for r in side.values())))
        print("sidecar decision failures :", dict(Counter(str(r.get("decision_failure")) for r in side.values()
                                                        if r.get("status") != "error")))
        print("sidecar attempts          :", dict(Counter(r.get("attempts", 1) for r in side.values())))
    del n


if __name__ == "__main__":
    main()

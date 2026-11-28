"""One-screen view of a run: python person_a_finqa/show_run.py data/runs/<prefix>   (no API, read-only)"""
import json, sys
from pathlib import Path
rows = {}
for l in Path(f"{sys.argv[1]}.sidecar.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l); rows[r["id"]] = r
for r in rows.values():
    v = r.get("verification") or {}
    print(f"\n{r['id']}  status={r.get('status')}  correct={r.get('is_correct')}  attempts={r.get('attempts', 1)}")
    print(f"  incomplete: {r.get('incomplete_reasons')}  alignment: {r.get('alignment_reason')}  conf={r.get('raw_confidence')}")
    print(f"  program: {r.get('program')!r}  answer: {r.get('answer')!r}  match_how={r.get('match_how')}")
    print(f"  entity={v.get('entity_match')} unit={v.get('unit_match')} temporal={v.get('temporal_match')} "
          f"decision={v.get('decision_match')}  decision_failure={r.get('decision_failure')}")
    if r.get("alignment_reason") or not str(r.get("answer", "x")).strip():
        print(f"  raw tail: {r.get('raw_text_tail')!r}")
    for f in (r.get("verification_diagnostics") or {}).get("facts", []):
        bad = [k for k in ("entity_ok", "value_ok", "unit_ok", "time_ok") if not f.get(k)]
        if bad:
            print(f"    fact FAIL {bad}: {f.get('entity')!r} = {f.get('value')} unit={f.get('unit')!r} time={f.get('time')!r} [{f.get('source_id')}]")

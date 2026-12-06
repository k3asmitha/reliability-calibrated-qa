"""
Person A. End-to-end FinQA pipeline for ONE example, plus a resumable batch runner.

  retrieval (BM25, sentence rows, top-k in document order)
    -> LLM extraction v2 (facts + program + reasoning + answer, with logprob confidence)
    -> gold-FREE verification features (verification_v2)
    -> is_correct (the ONLY place gold is used: answer_matching.match_gold)
    -> schema_v2 record  +  sidecar diagnostics

Two outputs per run:
  <prefix>.records.jsonl : schema_v2 records, ONLY for examples that are complete (confidence present, NLI present,
                           numeric fact values). These are what the calibrator may see.
  <prefix>.sidecar.jsonl : one line for EVERY example, complete or not, with status, reasons, and diagnostics
                           (alignment, retrieval recall vs gold evidence, human-answer agreement, per-fact checks).
Incomplete examples are never silently dropped: count them and report the rate.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.answer_matching import match_gold  # noqa: E402
from person_a_finqa.retrieval import (get_documents, get_gold_ids, rank, retrieval_features,  # noqa: E402,F401
                                      score_documents, select_evidence)
from person_a_finqa.scan_answer_forms import classify  # noqa: E402
from person_a_finqa.verification_v2 import coerce_number, verify  # noqa: E402

_AUTH_MARKERS = ("AuthenticationError", "UnauthorizedError", "invalid_api_key",
                 "Invalid API Key", "Error code: 401", "status_code: 401", "Set COHERE_API_KEY")
_HUMAN_AGREE = {"pct_answer__gold_decimal", "bare_answer__gold_same",
                "pct_answer__gold_percent_number", "bare_answer__gold_is_decimal_of_it"}


def human_answer_agrees(example):
    """Does FinQA's human-written qa.answer agree with the scored exe_ans? (label-noise flag, analysis only)"""
    qa = example["qa"]
    gold, ans = qa["exe_ans"], qa.get("answer")
    if ans is None:
        return None
    if isinstance(gold, str):
        return str(ans).strip().lower() == gold.strip().lower()
    return classify(ans, gold) in _HUMAN_AGREE


def operation_name(program):
    ops = re.findall(r"([a-z_]+)\(", program or "")
    return "+".join(ops) if ops else "unknown"


def _clean_facts(raw):
    out = []
    for f in raw:
        out.append({"entity": str(f.get("entity", "")), "value": coerce_number(f.get("value")),
                    "unit": str(f.get("unit", "")), "time": str(f.get("time", ""))})
    return out


def run_example(ex, llm_fn, k=15, tokenizer="regex", scorer=None, nli_fn=None):
    """
    llm_fn(question, evidence_blocks, cache_key) -> dict shaped like llm.extraction.extract_v2's result.
    nli_fn(premise, hypothesis) -> float in [0,1] (Person C's wrapper); None until it exists.
    Returns (record, sidecar).
    """
    qa = ex["qa"]
    question, gold = qa["question"], qa["exe_ans"]

    docs = get_documents(ex, "sentence")
    scores = score_documents(question, docs, tokenizer, scorer)
    evidence = select_evidence(docs, scores, k)
    retrieval_score, retrieval_margin = retrieval_features(scores)

    result = llm_fn(question, evidence, ex["id"])
    raw_facts = [f for f in (result.get("facts") if isinstance(result.get("facts"), list) else [])
                 if isinstance(f, dict)]
    program, answer = result.get("program", ""), str(result.get("answer", ""))

    evidence_by_id = {e["id"]: e["text"] for e in evidence}
    verification, vdiag = verify(raw_facts, program, answer, evidence_by_id, ex.get("table", []))
    cited = []
    for f in raw_facts:
        sid = str(f.get("source_id", "")).strip().strip("[]").strip()
        if sid in evidence_by_id and sid not in cited:
            cited.append(sid)
    premise_ids = cited or [e["id"] for e in sorted(evidence, key=lambda e: e["rank"])[:3]]
    nli = None
    if nli_fn is not None:
        # premise = only the blocks the model says it used: short enough for an NLI model's ~256-token window,
        # and it tests the model's OWN claim against its OWN cited evidence
        premise = " ".join(evidence_by_id[i] for i in premise_ids)
        nli = nli_fn(premise, f'The answer to the question "{question}" is {answer}.')
    verification["nli_entailment"] = nli

    match = match_gold(answer, gold)          # <- the only use of gold in this function's outputs
    facts = _clean_facts(raw_facts)

    record = {
        "domain": "finqa",
        "question": question,
        "evidence": [{"doc_id": e["id"], "text": e["text"], "span": [0, len(e["text"])],
                      "sim_score": e["score"]} for e in evidence],
        "retrieval_score": retrieval_score,
        "retrieval_margin": retrieval_margin,
        "facts": facts,
        "decision_procedure": {"type": "arithmetic", "operation": operation_name(program), "final_answer": answer},
        "raw_confidence": result.get("raw_confidence"),
        "confidence_method": "logprob",
        "verification": verification,
        "gold_answer": str(gold),
        "is_correct": bool(match["match"]),
    }

    gold_ids, got_ids = set(get_gold_ids(ex)), {e["id"] for e in evidence}
    reasons = []
    if result.get("alignment_failed"):
        reasons.append(f"alignment:{result.get('alignment_reason')}")
    if nli is None:
        reasons.append("nli_missing")
    if not facts:
        reasons.append("no_facts")
    if any(f["value"] is None for f in facts):
        reasons.append("fact_value_not_numeric")
    sidecar = {
        "id": ex["id"], "status": "complete" if not reasons else "incomplete", "incomplete_reasons": reasons,
        "from_cache": result.get("from_cache"), "alignment_reason": result.get("alignment_reason"),
        "alignment_diagnostics": result.get("alignment_diagnostics"),
        "match_how": match["how"], "human_answer_agrees": human_answer_agrees(ex),
        "retrieval_any_gold_in_evidence": bool(gold_ids & got_ids),   # gold used for DIAGNOSTICS only
        "retrieval_all_gold_in_evidence": bool(gold_ids) and gold_ids <= got_ids,
        "verification": verification, "is_correct": record["is_correct"],
        "raw_confidence": record["raw_confidence"],
        "verification_diagnostics": vdiag, "program": program, "answer": answer,
        "fact_sources": [f.get("source_id") for f in raw_facts], "nli_premise_ids": premise_ids,
        "finish_reason": result.get("finish_reason"), "raw_text_len": len(result.get("raw_text") or ""),
        "prose_before_json": result.get("prose_before_json"),
        "truncation_suspected": result.get("truncation_suspected"),
        "decision_failure": vdiag["decision"].get("failure"),
        "raw_text_tail": (result.get("raw_text") or "")[-200:],
    }
    return record, sidecar


def _read_sidecar(path):
    """id -> LAST row for that id. A crash can leave a truncated final line: it is skipped (= not done)."""
    rows = {}
    path = Path(path)
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[row["id"]] = row            # later lines supersede earlier ones (e.g. error, then success)
    return rows


def _ensure_trailing_newline(path):
    """A crash mid-write leaves a line with no newline; the next append would glue onto it and corrupt BOTH lines."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


# Alignment reasons that mean "the LLM response itself was unusable". Only these justify another paid call.
RETRY_ALIGNMENT_REASONS = ("json_parse_error", "truncated_max_tokens", "missing_fields")
MAX_CONSECUTIVE_ERRORS = 8   # stop the batch after this many API errors in a row (a rate-limit cascade)
MAX_ATTEMPTS = 5          # per example, counting the first try; stops a stubborn example burning the monthly budget


def effective_attempts(row):
    """Attempts that actually reached the API. An error caused by a missing API key never made a call, so it does
    not count (it must not use up the retry allowance of an example)."""
    err = str(row.get("error", ""))
    if row.get("status") == "error" and ("Set COHERE_API_KEY" in err or "TooManyRequests" in err):
        return 0                       # rejected before any work was done (no key / rate-limited): not a real attempt
    return row.get("attempts", 1)


def needs_retry(row, retry_incomplete=False):
    """
    Resume policy. Cohere at temperature 0 is (almost) deterministic, so re-calling an example whose RESPONSE was
    unusable (cut off at max_tokens, empty answer, bad JSON) just returns the same unusable response and burns budget
    (measured: 40 of 400 train and 38 of 400 dev examples are in that state). So by default:
      error                              -> retry  (network / rate limit / 5xx: the call never produced a response)
      complete                           -> never
      incomplete, ANY reason             -> do NOT retry (NLI-only gaps are filled for free by add_nli.py)
    With retry_incomplete=True (CLI --retry-incomplete; use it only AFTER you changed something that can change the
    response, e.g. max_tokens), incomplete rows whose extraction was unusable are retried too.
    In every retry case the attempt cap applies.
    """
    status = row.get("status")
    if status == "complete":
        return False
    if effective_attempts(row) >= MAX_ATTEMPTS:
        return False
    if status == "error":
        return True
    if not retry_incomplete:
        return False
    reason = str(row.get("alignment_reason") or "")
    return bool(reason)


def _load_done(sidecar_path, retry_incomplete=False):
    """(done_ids, attempts_by_id). done = latest row exists and needs no retry."""
    rows = _read_sidecar(sidecar_path)
    done = {i for i, r in rows.items() if not needs_retry(r, retry_incomplete)}
    return done, {i: effective_attempts(r) for i, r in rows.items()}


def export_records(out_prefix):
    """
    Rebuild <prefix>.records.jsonl from the sidecar (complete examples only, one line per id). Because the record is
    stored INSIDE the sidecar line, a crash can never leave an example marked done without its record, and this
    function is idempotent: run it any time to regenerate the file.
    """
    prefix = Path(out_prefix)
    rows = _read_sidecar(Path(f"{prefix}.sidecar.jsonl"))
    final = Path(f"{prefix}.records.jsonl")
    tmp = Path(f"{prefix}.records.jsonl.tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows.values():
            if r.get("status") == "complete" and r.get("record"):
                f.write(json.dumps(r["record"]) + "\n")
                n += 1
    os.replace(tmp, final)
    return n


def run_many(examples, llm_fn, out_prefix, retry_incomplete=False, force=False, **kw):
    """Resumable. Skips examples that are finished OR that failed only in a way a new LLM call cannot fix (see
    needs_retry). Failed extractions are retried, up to MAX_ATTEMPTS. Stops cleanly on a budget stop or an
    authentication failure without losing finished work."""
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    side_path = Path(f"{prefix}.sidecar.jsonl")
    _ensure_trailing_newline(side_path)
    done, attempts = _load_done(side_path, retry_incomplete)
    if force:                       # --reverify: recompute everything from the cache (no API); attempts not incremented
        done = set()
    sidecars = []
    consecutive_errors = 0
    for ex in examples:
        if ex["id"] in done:
            continue
        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            print(f"[stop] {consecutive_errors} API errors in a row: stopping instead of burning calls. "
                  f"Wait a few minutes, then re-run the same command (finished examples are kept).")
            break
        n_attempt = attempts.get(ex["id"], 0) + 1
        try:
            record, sidecar = run_example(ex, llm_fn, **kw)
        except Exception as exc:  # one bad example must not kill a paid run
            msg = f"{type(exc).__name__}: {exc}"
            if "budget guard" in msg:
                print(f"[stop] {msg}")
                break
            if any(m in msg for m in _AUTH_MARKERS):
                print(f"[stop] authentication failed, so the batch was aborted (nothing recorded for the rest). "
                      f"Fix the API key and re-run. {msg[:160]}")
                break
            record, sidecar = None, {"id": ex["id"], "status": "error", "error": msg[:300]}
        consecutive_errors = consecutive_errors + 1 if sidecar.get("status") == "error" else 0
        sidecar["attempts"] = attempts.get(ex["id"], 1) if force else n_attempt
        if n_attempt > 1 and not force:
            sidecar["retried"] = True
        with open(side_path, "a", encoding="utf-8") as f:       # ONE write commits sidecar + record together
            f.write(json.dumps({**sidecar, "record": record}, default=str) + "\n")
        sidecars.append(sidecar)
    export_records(prefix)
    return sidecars


def summarize(sidecars):
    n = len(sidecars)
    if not n:
        return "no new examples run"
    by = {}
    for s in sidecars:
        by[s["status"]] = by.get(s["status"], 0) + 1
    ok = [s for s in sidecars if s["status"] != "error"]
    pct = lambda c, t: f"{c}/{t} ({100 * c / t:.0f}%)" if t else "n/a"  # noqa: E731
    lines = [f"examples: {n} | status: {by} | retried this run: {sum(1 for s in sidecars if s.get('retried'))}"]
    if not ok:
        return "\n".join(lines)
    align_fail = sum(1 for s in ok if s.get("alignment_reason"))
    lines.append(f"alignment problems (confidence withheld or flagged): {pct(align_fail, len(ok))}")
    lines.append(f"retrieval: any gold in evidence {pct(sum(s['retrieval_any_gold_in_evidence'] for s in ok), len(ok))}, "
                 f"all gold {pct(sum(s['retrieval_all_gold_in_evidence'] for s in ok), len(ok))}")
    for key in ("entity_match", "unit_match", "temporal_match", "decision_match"):
        lines.append(f"verification.{key} true: {pct(sum(bool(s['verification'][key]) for s in ok), len(ok))}")
    lines.append(f"is_correct: {pct(sum(s['is_correct'] for s in ok), len(ok))}")
    agree = [s for s in ok if s.get("human_answer_agrees") is not None]
    lines.append(f"human answer agrees with scored gold: {pct(sum(s['human_answer_agrees'] for s in agree), len(agree))}")
    return "\n".join(lines)

"""
Person A. Retrieval recall diagnostic (also the Week 4 "standalone retrieval diagnostic" the locked
doc makes mandatory), reporting BOTH definitions side by side:

  any-gold recall@k : at least one gold evidence item is in the top k  (what C's Hit@5 measures)
  all-gold recall@k : EVERY gold evidence item is in the top k          (what actually bounds accuracy)

FinQA questions usually need 2+ facts (e.g. both years' values), so any-gold flatters retrieval:
a reader that is missing one operand cannot compute the answer.

Candidate construction is copied from Person C's benchmark_retrieval.py (text_N indexes
pre_text+post_text in sequence; table_N indexes table rows) so numbers are directly comparable.

Run from repo root, e.g.:
    python person_a_finqa/retrieval_recall.py --method bm25   --n 400
    python person_a_finqa/retrieval_recall.py --method minilm --n 400
    python person_a_finqa/retrieval_recall.py --method bm25   --n 400 --sample stratified --seed 13
    python person_a_finqa/retrieval_recall.py --method bm25 --validate-template      # no model needed
    python person_a_finqa/retrieval_recall.py --method bm25 --n 400 --row-format sentence
Add --samples to print 3 gold table-evidence strings next to their raw rows.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "finqa" / "train.json"
KS = (1, 3, 5, 10, 15, 20)


def normalize_text(text):
    return " ".join(str(text).lower().split())


def row_sentence(header, row):
    """
    FinQA's own rendering of a table row (observed in gold_inds, e.g.
    'the granted of number of shares ( in thousands ) is 607 ; ...'): an optional caption
    (header[0]) followed by 'the <row label> of <column header> is <value> ;' for every cell.
    Puts the COLUMN HEADER words into each row's text, which raw 'a | 1 | 2' rows lack.
    """
    caption = str(header[0]).strip() if header else ""
    label = str(row[0]).strip() if row else ""
    parts = []
    for j in range(1, len(row)):
        col = str(header[j]).strip() if j < len(header) else ""
        parts.append(f"the {label} of {col} is {str(row[j]).strip()} ;")
    text = " ".join(parts)
    return f"{caption} {text}".strip() if caption else text


def get_documents(example, row_format="raw"):
    """Same as C's benchmark: text IDs span pre_text+post_text; table IDs are row indices.
    row_format='sentence' renders table rows (index >= 1) with row_sentence(); 'raw' is C's."""
    documents, text_index = [], 0
    for field in ("pre_text", "post_text"):
        items = example.get(field, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, str) and item.strip():
                documents.append({"id": f"text_{text_index}", "text": item, "source": field})
            text_index += 1
    table = example.get("table", [])
    if isinstance(table, list):
        for row_index, row in enumerate(table):
            if isinstance(row, list) and row_format == "sentence" and row_index >= 1 and isinstance(table[0], list):
                text = row_sentence(table[0], row)
            else:
                text = " | ".join(str(c) for c in row) if isinstance(row, list) else str(row)
            if text.strip():
                documents.append({"id": f"table_{row_index}", "text": text, "source": "table"})
    return documents


def get_gold_ids(example):
    gold = example.get("qa", {}).get("gold_inds", {})
    if not isinstance(gold, dict):
        return {}
    return {str(k): v for k, v in gold.items() if isinstance(v, str) and v.strip()}


# ---------------------------------------------------------------- pure metric logic (unit-tested)
def evaluate_ranking(examples, rank_fn, ks=KS, row_format="raw"):
    """
    rank_fn(question, documents) -> list of document indices, best first.
    Returns a dict of counts; see print_report for the presentation.
    """
    res = {
        "evaluated": 0, "skipped": 0,
        "any": {k: 0 for k in ks}, "all": {k: 0 for k in ks},
        "gold_missing_from_candidates": 0,
        "by_n_gold": defaultdict(lambda: {"n": 0, "any": {k: 0 for k in ks}, "all": {k: 0 for k in ks}}),
        "latencies_ms": [],
    }
    for ex in examples:
        question = ex.get("qa", {}).get("question", "")
        docs = get_documents(ex, row_format)
        gold = set(get_gold_ids(ex))
        if not question.strip() or not docs or not gold:
            res["skipped"] += 1
            continue
        cand_ids = [d["id"] for d in docs]
        t0 = time.perf_counter()
        order = rank_fn(question, docs)
        res["latencies_ms"].append((time.perf_counter() - t0) * 1000)
        ranked = [cand_ids[i] for i in order]
        if not gold <= set(cand_ids):
            res["gold_missing_from_candidates"] += 1
        bucket = res["by_n_gold"][min(len(gold), 3)]          # 1, 2, 3+ gold items
        bucket["n"] += 1
        res["evaluated"] += 1
        for k in ks:
            top = set(ranked[:k])
            any_hit = bool(gold & top)
            all_hit = gold <= top
            res["any"][k] += any_hit
            res["all"][k] += all_hit
            bucket["any"][k] += any_hit
            bucket["all"][k] += all_hit
    return res


def template_match_rate(examples, show=5):
    """How often does row_sentence() reproduce FinQA's OWN gold table text (whitespace-normalised)?"""
    total = exact = 0
    bad = []
    for ex in examples:
        table = ex.get("table", [])
        for gid, gtext in get_gold_ids(ex).items():
            if not gid.startswith("table_"):
                continue
            idx = int(gid.split("_")[1])
            if idx < 1 or idx >= len(table) or not isinstance(table[0], list):
                continue
            total += 1
            mine = row_sentence(table[0], table[idx])
            if normalize_text(mine) == normalize_text(gtext):
                exact += 1
            elif len(bad) < show:
                bad.append((gid, gtext, mine))
    return total, exact, bad


# ---------------------------------------------------------------- rankers (thin wrappers)
def make_bm25_ranker(tokenizer="whitespace"):
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        sys.exit("pip install rank-bm25")
    from person_a_finqa.retrieval import tokenize

    def rank(question, docs):
        tokenized = [tokenize(d["text"], tokenizer) or ["<empty>"] for d in docs]
        scores = BM25Okapi(tokenized).get_scores(tokenize(question, tokenizer))
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return rank


def make_minilm_ranker():
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("pip install sentence-transformers")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def rank(question, docs):
        dv = model.encode([normalize_text(d["text"]) for d in docs], batch_size=32,
                          normalize_embeddings=True, show_progress_bar=False)
        qv = model.encode([normalize_text(question)], normalize_embeddings=True,
                          show_progress_bar=False)[0]
        scores = np.dot(dv, qv)
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return rank


# ---------------------------------------------------------------- reporting
def print_report(res, label, ks=KS):
    n = res["evaluated"]
    print(f"\n{'=' * 64}\n{label}: evaluated {n} (skipped {res['skipped']})")
    if not n:
        return
    print(f"examples whose gold IDs are not all in the candidate pool: {res['gold_missing_from_candidates']}")
    print(f"{'k':>4} | {'any-gold':>16} | {'all-gold':>16}")
    for k in ks:
        print(f"{k:>4} | {res['any'][k]:>4}/{n} {100*res['any'][k]/n:5.1f}% | "
              f"{res['all'][k]:>4}/{n} {100*res['all'][k]/n:5.1f}%")
    print("\nby number of gold evidence items (3 = 3 or more):")
    for g in sorted(res["by_n_gold"]):
        b = res["by_n_gold"][g]
        row = "  ".join(f"@{k}: any {100*b['any'][k]/b['n']:4.1f}% all {100*b['all'][k]/b['n']:4.1f}%"
                        for k in (5,) if k in ks)
        print(f"  gold items={g}: n={b['n']:4d}  {row}")
    lat = sorted(res["latencies_ms"])
    print(f"\nmean ranking latency: {sum(lat)/len(lat):.3f} ms | median {lat[len(lat)//2]:.3f} ms")


def print_table_samples(examples, limit=3):
    print("\nGOLD TABLE EVIDENCE vs RAW ROW (is raw pipe-joined text hurting retrieval?):")
    shown = 0
    for ex in examples:
        gold = get_gold_ids(ex)
        table = ex.get("table", [])
        for gid, gtext in gold.items():
            if gid.startswith("table_"):
                idx = int(gid.split("_")[1])
                if idx < len(table):
                    print(f"  {gid}\n    gold text : {gtext}\n    raw row   : {' | '.join(map(str, table[idx]))}")
                    shown += 1
                    break
        if shown >= limit:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["bm25", "minilm"], required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--sample", choices=["first", "stratified"], default="first")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--row-format", choices=["raw", "sentence"], default="raw")
    ap.add_argument("--validate-template", action="store_true")
    ap.add_argument("--tokenizer", choices=["whitespace", "regex"], default="whitespace")
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    if args.sample == "first":
        examples = data[:args.n]
    else:
        from person_a_finqa.sampling import stratified_sample
        examples, _ = stratified_sample(data, args.n, seed=args.seed)

    if args.validate_template:
        total, exact, bad = template_match_rate(data)   # whole split, no API, no model
        print(f"row_sentence() reproduces FinQA's gold table text exactly: {exact}/{total} "
              f"({100*exact/max(total,1):.1f}%)")
        for gid, gold_text, mine in bad:
            print(f"  MISMATCH {gid}\n    gold: {gold_text}\n    mine: {mine}")
        return

    ranker = make_bm25_ranker(args.tokenizer) if args.method == "bm25" else make_minilm_ranker()
    res = evaluate_ranking(examples, ranker, row_format=args.row_format)
    print_report(res, f"{args.method} | rows={args.row_format} | tok={args.tokenizer} | sample={args.sample} n={args.n}")
    if args.samples:
        print_table_samples(examples)


if __name__ == "__main__":
    main()

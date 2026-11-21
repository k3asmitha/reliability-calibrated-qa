"""
Person A. Retrieval for FinQA: BM25 over per-example candidates, table rows rendered as sentences.

Decision (2026-11-10, from person_a_finqa/retrieval_recall.py on the first 400 train examples):
  BM25 + sentence rows: any-gold@5 89.5%, all-gold@5 64.5%, all-gold@10 80.5%   (~1 ms/example)
  MiniLM + sentence rows: 90.8% / 67.0% / 82.5%                                  (~800 ms/example)
  BM25 + raw rows (original benchmark): 66.5% / 38.2% / 55.8%
The raw rows lacked the COLUMN HEADER words; FinQA's own gold table evidence is a sentence rendering that
includes them, and rendering rows that way closes almost all of MiniLM's advantage.

Candidate IDs follow Person C's benchmark: text_N indexes pre_text then post_text in sequence (empty items still
advance the index); table_N is the table row index.
"""
import re

_ALNUM = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z]+")


def normalize_text(text):
    return " ".join(str(text).lower().split())


def tokenize(text, mode="whitespace"):
    """'whitespace' = what C's benchmark used. 'regex' = numbers and words only (drops punctuation)."""
    t = normalize_text(text)
    if mode == "whitespace":
        return t.split()
    if mode == "regex":
        return _ALNUM.findall(t)
    raise ValueError(f"unknown tokenizer mode {mode!r}")


def row_sentence(header, row):
    """
    FinQA's own rendering of a table row (observed in gold_inds, e.g.
    'the granted of number of shares ( in thousands ) is 607 ; ...'): an optional caption (header[0]) followed by
    'the <row label> of <column header> is <value> ;' for every cell. Reproduces FinQA's text exactly for 96.5% of
    7,473 gold table items on train; the printed mismatches were only spacing around punctuation.
    """
    caption = str(header[0]).strip() if header else ""
    label = str(row[0]).strip() if row else ""
    parts = []
    for j in range(1, len(row)):
        col = str(header[j]).strip() if j < len(header) else ""
        parts.append(f"the {label} of {col} is {str(row[j]).strip()} ;")
    text = " ".join(parts)
    return f"{caption} {text}".strip() if caption else text


def get_documents(example, row_format="sentence"):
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
            if isinstance(row, list) and row_format == "sentence" and row_index >= 1 \
                    and table and isinstance(table[0], list):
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


def _default_scorer(tokenized_docs, tokenized_query):
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise RuntimeError("pip install rank-bm25") from exc
    return [float(s) for s in BM25Okapi(tokenized_docs).get_scores(tokenized_query)]


def score_documents(question, docs, tokenizer="whitespace", scorer=None):
    """BM25 score per document, aligned with `docs`. `scorer` is injectable for tests."""
    if not docs:
        return []
    tokenized = [tokenize(d["text"], tokenizer) or ["<empty>"] for d in docs]
    return (scorer or _default_scorer)(tokenized, tokenize(question, tokenizer))


def rank(scores):
    """Document indices best-first; ties broken by original order (deterministic)."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def retrieval_features(scores):
    """(retrieval_score, retrieval_margin) = top-1 score and its gap to the runner-up."""
    if not scores:
        return 0.0, 0.0
    ordered = sorted(scores, reverse=True)
    return float(ordered[0]), float(ordered[0] - ordered[1]) if len(ordered) > 1 else float(ordered[0])


def select_evidence(docs, scores, k):
    """Top-k documents by score, returned in ORIGINAL document order, each annotated with its rank and score."""
    order = rank(scores)
    ranks = {idx: r + 1 for r, idx in enumerate(order)}
    chosen = sorted(order[:k])
    return [{"id": docs[i]["id"], "text": docs[i]["text"], "source": docs[i]["source"],
             "rank": ranks[i], "score": float(scores[i])} for i in chosen]

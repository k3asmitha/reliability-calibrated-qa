
import re

from rank_bm25 import BM25Okapi


def tokenize(text):
    """Convert text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def build_passages(article_text, chunk_size=180, overlap=40):
    """Divide article text into overlapping passages with offsets."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size."
        )

    if not isinstance(article_text, str) or not article_text.strip():
        return []

    tokens = list(re.finditer(r"\S+", article_text))

    if not tokens:
        return []

    passages = []
    step = chunk_size - overlap

    for start_index in range(0, len(tokens), step):
        end_index = min(start_index + chunk_size, len(tokens))

        start_char = tokens[start_index].start()
        end_char = tokens[end_index - 1].end()

        passages.append({
            "text": article_text[start_char:end_char],
            "start_char": start_char,
            "end_char": end_char,
        })

        if end_index == len(tokens):
            break

    return passages


def build_retrieval_query(record):
    """Build a query exclusively from ICO prompt fields."""
    fields = [
        record.get("outcome", ""),
        record.get("intervention", ""),
        record.get("comparator", ""),
    ]

    return " ".join(
        str(value)
        for value in fields
        if value is not None and str(value).strip()
    ).strip()


def retrieve_evidence(
    record,
    top_k=5,
    chunk_size=180,
    overlap=40,
):
    """Retrieve article passages using BM25."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    article_text = record.get("article_text", "")
    query = build_retrieval_query(record)

    passages = build_passages(
        article_text,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    query_tokens = tokenize(query)

    if not query_tokens or not passages:
        return {
            "query": query,
            "retrieved_passages": [],
            "retrieval_score": None,
            "retrieval_margin": None,
            "retrieval_complete": False,
            "incomplete_reason": "empty_query_or_article",
        }

    tokenized_passages = [
        tokenize(passage["text"])
        for passage in passages
    ]

    if not any(tokenized_passages):
        return {
            "query": query,
            "retrieved_passages": [],
            "retrieval_score": None,
            "retrieval_margin": None,
            "retrieval_complete": False,
            "incomplete_reason": "no_indexable_passages",
        }

    # Build BM25 index and score all passages.
    bm25 = BM25Okapi(tokenized_passages)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(passages)),
        key=lambda index: scores[index],
        reverse=True,
    )

    selected_indices = ranked_indices[:top_k]

    retrieved_passages = []

    for rank, index in enumerate(selected_indices, start=1):
        passage = passages[index]

        retrieved_passages.append({
            "rank": rank,
            "text": passage["text"],
            "score": float(scores[index]),
            "start_char": passage["start_char"],
            "end_char": passage["end_char"],
        })

    top_score = float(scores[ranked_indices[0]])
    second_score = (
        float(scores[ranked_indices[1]])
        if len(ranked_indices) >= 2
        else None
    )

    retrieval_margin = (
        top_score - second_score
        if second_score is not None
        else None
    )

    # Check lexical overlap independently of BM25 score sign.
    query_terms = set(query_tokens)

    has_lexical_overlap = any(
        query_terms.intersection(set(passage_tokens))
        for passage_tokens in tokenized_passages
    )

    if not has_lexical_overlap:
        return {
            "query": query,
            "retrieved_passages": retrieved_passages,
            "retrieval_score": top_score,
            "retrieval_margin": retrieval_margin,
            "retrieval_complete": False,
            "incomplete_reason": "no_lexical_overlap",
        }

    if second_score is None:
        return {
            "query": query,
            "retrieved_passages": retrieved_passages,
            "retrieval_score": top_score,
            "retrieval_margin": None,
            "retrieval_complete": False,
            "incomplete_reason": "fewer_than_two_passages",
        }

    return {
        "query": query,
        "retrieved_passages": retrieved_passages,
        "retrieval_score": top_score,
        "retrieval_margin": retrieval_margin,
        "retrieval_complete": True,
        "incomplete_reason": None,
    }

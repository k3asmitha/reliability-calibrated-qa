from collections import Counter
from pathlib import Path

import pandas as pd

from person_b_ei.src.dataset_loader import SPLIT_FILES, normalize_pmcid
from person_b_ei.src.retrieval import retrieve_evidence


DATA_DIR = Path("data/evidence_inference")
SPLIT = "validation"

TOP_K = 10
CHUNK_SIZE = 180
OVERLAP = 40

# A passage must cover at least 50% of a gold evidence span.
MIN_SPAN_COVERAGE = 0.50


def is_true(value):
    return str(value).strip().lower() in {"true", "1"}


def load_retrieval_records(data_dir, split):
    annotations = pd.read_csv(
        data_dir / "annotations_merged.csv",
        dtype={"PromptID": "string", "PMCID": "string"},
    )

    prompts = pd.read_csv(
        data_dir / "prompts_merged.csv",
        dtype={"PromptID": "string", "PMCID": "string"},
    )

    article_ids = {
        normalize_pmcid(line)
        for line in (
            data_dir / "splits" / SPLIT_FILES[split]
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    annotations["PMCID"] = annotations["PMCID"].map(normalize_pmcid)
    prompts["PMCID"] = prompts["PMCID"].map(normalize_pmcid)

    prompts = prompts[prompts["PMCID"].isin(article_ids)].copy()

    if prompts["PromptID"].duplicated().any():
        raise ValueError("Duplicate PromptID entries in prompts file.")

    annotations_by_prompt = {
        prompt_id: group
        for prompt_id, group in annotations.groupby("PromptID")
    }

    article_cache = {}
    records = []

    for _, prompt in prompts.iterrows():
        prompt_id = str(prompt["PromptID"])
        pmcid = prompt["PMCID"]

        if pmcid not in article_cache:
            path = data_dir / "txt_files" / f"PMC{pmcid}.txt"
            if not path.exists():
                raise FileNotFoundError(path)

            article_cache[pmcid] = path.read_text(encoding="utf-8")

        records.append({
            "prompt_id": prompt_id,
            "doc_id": pmcid,
            "outcome": str(prompt["Outcome"]),
            "intervention": str(prompt["Intervention"]),
            "comparator": str(prompt["Comparator"]),
            "article_text": article_cache[pmcid],
            "annotations": annotations_by_prompt.get(
                prompt_id, pd.DataFrame()
            ),
        })

    return records


def extract_gold_spans(record, stats):
    spans = set()
    article_length = len(record["article_text"])
    usable_rows = 0

    for _, annotation in record["annotations"].iterrows():
        stats["annotation_rows"] += 1

        if not is_true(annotation.get("Valid Reasoning")):
            continue

        stats["valid_reasoning_rows"] += 1

        start = annotation.get("Evidence Start")
        end = annotation.get("Evidence End")

        if pd.isna(start) or pd.isna(end):
            stats["missing_offsets"] += 1
            continue

        start, end = int(start), int(end)

        if start < 0 or end <= start or end > article_length:
            stats["invalid_offsets"] += 1
            continue

        usable_rows += 1
        spans.add((start, end))

    stats["usable_annotation_rows"] += usable_rows
    stats["duplicate_rows"] += usable_rows - len(spans)

    return sorted(spans)

def passage_covers_span(passage, span):
    p_start = passage["start_char"]
    p_end = passage["end_char"]
    g_start, g_end = span

    intersection = max(
        0,
        min(p_end, g_end) - max(p_start, g_start)
    )

    return intersection / (g_end - g_start) >= MIN_SPAN_COVERAGE


def main():
    if SPLIT not in SPLIT_FILES:
        raise ValueError(f"Unknown split: {SPLIT}")

    records = load_retrieval_records(DATA_DIR, SPLIT)

    stats = Counter()
    results = []

    for record in records:
        stats["total_prompts"] += 1

        gold_spans = extract_gold_spans(record, stats)

        if not gold_spans:
            stats["prompts_without_evidence"] += 1
            continue

        stats["prompts_with_evidence"] += 1
        stats["unique_gold_spans"] += len(gold_spans)

        retrieval = retrieve_evidence(
            record,
            top_k=TOP_K,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )

        passages = retrieval.get("retrieved_passages", [])
        stats["prompts_with_retrieval"] += bool(passages)

        span_ranks = []

        for span in gold_spans:
            rank = next(
                (
                    passage["rank"]
                    for passage in passages
                    if passage_covers_span(passage, span)
                ),
                None,
            )
            span_ranks.append(rank)

        row = {
            "prompt_id": record["prompt_id"],
            "gold_span_count": len(gold_spans),
        }

        for k in (1, 5, 10):
            retrieved_count = sum(
                rank is not None and rank <= k
                for rank in span_ranks
            )

            row[f"recall_{k}"] = retrieved_count / len(gold_spans)
            row[f"hit_{k}"] = int(retrieved_count > 0)

            reciprocal_rank = (
                1 / min(
                    rank for rank in span_ranks
                    if rank is not None and rank <= k
                )
                if any(
                    rank is not None and rank <= k
                    for rank in span_ranks
                )
                else 0
            )

            row[f"mrr_{k}"] = reciprocal_rank

            stats[f"retrieved_spans_{k}"] += retrieved_count

        results.append(row)

    if not results:
        raise RuntimeError("No prompts with usable gold evidence.")

    df = pd.DataFrame(results)

    print(f"\nBM25 RETRIEVAL EVALUATION: {SPLIT.upper()}")
    print("=" * 55)

    print("\nDataset statistics:")
    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nPrompt-level macro metrics:")
    for k in (1, 5, 10):
        print(
            f"Recall@{k}: {df[f'recall_{k}'].mean():.4f} | "
            f"Hit@{k}: {df[f'hit_{k}'].mean():.4f} | "
            f"MRR@{k}: {df[f'mrr_{k}'].mean():.4f}"
        )

    print("\nMicro span recall:")
    for k in (1, 5, 10):
        print(
            f"Recall@{k}: "
            f"{stats[f'retrieved_spans_{k}'] / stats['unique_gold_spans']:.4f}"
        )

    print("\nEvaluation configuration:")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Overlap: {OVERLAP}")
    print(f"Top K: {TOP_K}")
    print(f"Minimum gold-span coverage: {MIN_SPAN_COVERAGE:.0%}")


if __name__ == "__main__":
    main()


from pathlib import Path

from person_b_ei.src.dataset_loader import load_split
from person_b_ei.src.retrieval import retrieve_evidence


DATA_DIR = "data/evidence_inference"
OUTPUT_FILE = Path(
    "data/runs/person_b_ei_top10_review_examples_11_30.txt"
)

START_INDEX = 10  # Zero-based: example 11
END_INDEX = 30    # Excludes example 31

TOP_K = 10
CHUNK_SIZE = 180
OVERLAP = 40


def main():
    records = load_split(DATA_DIR, split="train")
    selected_records = records[START_INDEX:END_INDEX]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    lines = []

    for example_number, record in enumerate(
        selected_records, start=START_INDEX + 1
    ):
        result = retrieve_evidence(
            record,
            top_k=TOP_K,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )

        lines.append("\n" + "=" * 100)
        lines.append(f"EXAMPLE {example_number}")
        lines.append("=" * 100)
        lines.append(f"Prompt ID: {record['prompt_id']}")
        lines.append(f"Question: {record['question']}")
        lines.append(f"Retrieval status: {result['retrieval_complete']}")
        lines.append(f"BM25 top score: {result['retrieval_score']}")
        lines.append(f"BM25 margin: {result['retrieval_margin']}")

        for passage in result["retrieved_passages"]:
            rank = passage["rank"]
            marker = "  <-- TOP-5 CUTOFF" if rank == 5 else ""

            lines.append(
                f"\n--- RANK {rank} "
                f"(score={passage['score']:.4f}){marker} ---"
            )
            lines.append(passage["text"])

    OUTPUT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Examples reviewed: {len(selected_records)}")
    print(f"Example range: {START_INDEX + 1}–{START_INDEX + len(selected_records)}")
    print(f"Passages per example: {TOP_K}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Overlap: {OVERLAP}")
    print(f"\nReview saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

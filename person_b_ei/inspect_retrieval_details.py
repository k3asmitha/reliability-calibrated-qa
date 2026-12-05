
from person_b_ei.src.dataset_loader import load_split
from person_b_ei.src.retrieval import retrieve_evidence

DATA_DIR = "data/evidence_inference"
TARGET_EXAMPLES = [4, 8, 9, 10]


def main():
    records = load_split(DATA_DIR, split="train")

    for example_number in TARGET_EXAMPLES:
        record = records[example_number - 1]

        result = retrieve_evidence(
            record,
            top_k=10,
            chunk_size=180,
            overlap=40,
        )

        print("\n" + "=" * 100)
        print(f"EXAMPLE {example_number}")
        print("=" * 100)

        print("QUESTION:", record["question"])
        print("RETRIEVAL COMPLETE:", result["retrieval_complete"])
        print("BM25 SCORE:", result["retrieval_score"])
        print("MARGIN:", result["retrieval_margin"])

        for passage in result["retrieved_passages"]:
            print(
                f"\n--- RANK {passage['rank']} "
                f"(score={passage['score']:.4f}) ---"
            )
            print(passage["text"])


if __name__ == "__main__":
    main()

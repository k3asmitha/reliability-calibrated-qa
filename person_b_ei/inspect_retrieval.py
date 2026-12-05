
from person_b_ei.src.dataset_loader import load_split
from person_b_ei.src.retrieval import retrieve_evidence


DATA_DIR = "data/evidence_inference"
NUM_EXAMPLES = 10


def main():
    records = load_split(DATA_DIR, split="train")

    print(f"Loaded {len(records)} training examples.")
    print(f"Inspecting the first {min(NUM_EXAMPLES, len(records))} examples.")

    for index, record in enumerate(records[:NUM_EXAMPLES], start=1):
        result = retrieve_evidence(record)

        print("\n" + "=" * 90)
        print(f"EXAMPLE {index}")
        print("=" * 90)

        # Show the prompt, but not its gold label or annotation evidence.
        print("QUESTION:")
        print(record["question"])

        print("\nRETRIEVAL STATUS:")
        print("Complete:", result["retrieval_complete"])
        print("Incomplete reason:", result["incomplete_reason"])
        print("BM25 score:", result["retrieval_score"])
        print("Retrieval margin:", result["retrieval_margin"])

        passages = result["retrieved_passages"]

        if not passages:
            print("\nNo passages retrieved.")
            continue

        for passage in passages[:2]:
            print(f"\n--- PASSAGE RANK {passage['rank']} ---")
            print("Passage score:", passage["score"])
            print(passage["text"][:1000])


if __name__ == "__main__":
    main()


from pathlib import Path

from person_b_ei.src.dataset_loader import load_split
from person_b_ei.src.retrieval import retrieve_evidence
from person_b_ei.src.evidence_processing import build_evidence_packet


# Dataset location relative to the repository root
DATA_DIR = Path("data/evidence_inference")

# Inspection settings
NUM_EXAMPLES = 10
TOP_K = 10
CHUNK_SIZE = 180
OVERLAP = 40


def validate_passage_offsets(record, evidence_packet):
    """
    Verify that every retrieved passage exactly matches
    the original article text at its recorded character offsets.

    Returns the number of passages validated.
    """
    article_text = record["article_text"]
    validated_count = 0

    for passage in evidence_packet["retrieval"]["passages"]:
        start = passage["start_char"]
        end = passage["end_char"]

        if not isinstance(start, int) or not isinstance(end, int):
            raise AssertionError(
                f"Invalid offsets for {passage['passage_id']} "
                f"in prompt {record['prompt_id']}"
            )

        if start < 0 or end < start or end > len(article_text):
            raise AssertionError(
                f"Out-of-range offsets for {passage['passage_id']} "
                f"in prompt {record['prompt_id']}"
            )

        original_text = article_text[start:end]

        if original_text != passage["text"]:
            raise AssertionError(
                f"Offset mismatch for {passage['passage_id']} "
                f"in prompt {record['prompt_id']}"
            )

        validated_count += 1

    return validated_count


def inspect_packet(index, evidence_packet, validated_count):
    """
    Print useful evidence packet information without displaying
    gold labels or human annotation evidence.
    """
    print("\n" + "=" * 80)
    print(f"EXAMPLE {index}")
    print("=" * 80)

    print("Prompt ID:", evidence_packet["prompt_id"])
    print("Document ID:", evidence_packet["doc_id"])
    print("Question:", evidence_packet["question"])
    print("ICO:", evidence_packet["ico"])

    retrieval = evidence_packet["retrieval"]

    print("\nRetrieval information")
    print("-" * 40)
    print("Query:", retrieval["query"])
    print("Retrieval available:", retrieval["retrieval_available"])
    print("Retrieval score:", retrieval["retrieval_score"])
    print("Retrieval margin:", retrieval["retrieval_margin"])
    print("Number of passages:", len(retrieval["passages"]))

    print(
        "Offset validation:",
        f"PASS ({validated_count} passages)"
    )

    for passage in retrieval["passages"][:3]:
        print("\n" + "-" * 60)
        print(
            f"{passage['passage_id']} | "
            f"Rank: {passage['rank']} | "
            f"Score: {passage['score']}"
        )

        print(
            f"Character offsets: "
            f"{passage['start_char']}-{passage['end_char']}"
        )

        print("Passage text:")
        print(passage["text"][:500])


def main():
    print("Loading Evidence Inference training data...")

    records = load_split(
        data_dir=DATA_DIR,
        split="train",
    )

    print(f"Loaded {len(records)} training records.")

    if not records:
        raise RuntimeError("No training records were loaded.")

    total_passages = 0
    total_validated = 0
    available_packets = 0

    print("\nBuilding and validating evidence packets...")

    for index, record in enumerate(
        records[:NUM_EXAMPLES],
        start=1,
    ):
        # Step 1: Retrieve the top 10 passages using BM25.
        retrieval_result = retrieve_evidence(
            record,
            top_k=TOP_K,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )

        # Step 2: Build a gold-free evidence packet.
        evidence_packet = build_evidence_packet(
            record,
            retrieval_result,
        )

        # Step 3: Validate exact passage-to-article offsets.
        validated_count = validate_passage_offsets(
            record,
            evidence_packet,
        )

        # Step 4: Update inspection statistics.
        total_passages += len(
            evidence_packet["retrieval"]["passages"]
        )

        total_validated += validated_count

        if evidence_packet["retrieval"]["retrieval_available"]:
            available_packets += 1

        # Step 5: Display the packet.
        inspect_packet(
            index,
            evidence_packet,
            validated_count,
        )

    print("\n" + "=" * 80)
    print("FINAL INSPECTION SUMMARY")
    print("=" * 80)

    print("Training records loaded:", len(records))
    print("Examples inspected:", min(NUM_EXAMPLES, len(records)))
    print("Packets with retrieved evidence:", available_packets)
    print("Total retrieved passages:", total_passages)
    print("Successfully validated offsets:", total_validated)

    if total_passages == total_validated:
        print("\nPASS: All retrieved passage offsets match original article text.")
    else:
        raise AssertionError("Some passage offsets failed validation.")

    print("\nEvidence packet inspection completed successfully.")


if __name__ == "__main__":
    main()

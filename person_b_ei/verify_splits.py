
from pathlib import Path

DATA_DIR = Path("data/evidence_inference/splits")

SPLIT_FILES = {
    "train": "train_article_ids.txt",
    "validation": "validation_article_ids.txt",
    "test": "test_article_ids.txt",
}


def load_ids(filename):
    path = DATA_DIR / filename
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def main():
    splits = {
        name: load_ids(filename)
        for name, filename in SPLIT_FILES.items()
    }

    for name, article_ids in splits.items():
        print(f"{name}: {len(article_ids)} unique article IDs")

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    print("\nOverlap checks:")
    all_clear = True

    for first, second in pairs:
        overlap = splits[first] & splits[second]
        print(f"{first} vs {second}: {len(overlap)} overlapping IDs")

        if overlap:
            all_clear = False
            print("Overlapping IDs:", sorted(overlap)[:20])

    if all_clear:
        print("\nPASS: No article IDs overlap across the three splits.")
    else:
        print("\nFAIL: Article ID overlap detected. Do not proceed to final evaluation.")


if __name__ == "__main__":
    main()

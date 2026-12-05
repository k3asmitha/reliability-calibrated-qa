from collections import Counter

from person_b_ei.src.dataset_loader import load_split

records = load_split("data/evidence_inference", "validation")

stats = Counter()

for record in records:
    article = record["article_text"]

    for annotation in record["annotations"]:
        stats["total_annotations"] += 1

        start = annotation.get("Evidence Start")
        end = annotation.get("Evidence End")

        if start is None or end is None:
            stats["missing_offsets"] += 1
            continue

        start, end = int(start), int(end)

        if start < 0 or end <= start:
            stats["negative_or_invalid_offsets"] += 1
            continue

        stats["positive_spans"] += 1

        if end > len(article):
            stats["out_of_bounds"] += 1
            continue

        snippet = article[start:end]

        if snippet.strip():
            stats["nonempty_spans"] += 1

        abstract = str(annotation.get("In Abstract", "")).lower()
        reasoning = str(annotation.get("Valid Reasoning", "")).lower()

        if abstract == "true":
            stats["abstract_spans"] += 1
        elif abstract == "false":
            stats["fulltext_spans"] += 1

        if reasoning == "true":
            stats["valid_reasoning_spans"] += 1
            if snippet.strip():
                stats["valid_reasoning_nonempty"] += 1

print("Validation prompts loaded:", len(records))
print("\nEvidence offset statistics:")

for key, value in stats.items():
    print(f"{key}: {value}")

from person_b_ei.src.dataset_loader import load_split

records = load_split("data/evidence_inference", "train")

checked = 0
matched = 0

print("Checking annotated evidence spans...\n")

for record in records:
    for annotation in record["annotations"]:
        start = annotation.get("Evidence Start")
        end = annotation.get("Evidence End")

        if start is None or end is None:
            continue

        start, end = int(start), int(end)

        if start < 0 or end <= start:
            continue

        snippet = record["article_text"][start:end]
        ok = bool(snippet.strip())

        checked += 1
        matched += int(ok)

        if checked <= 10:
            print(
                "Prompt:", record["prompt_id"],
                "| Article:", record["doc_id"],
                "| In Abstract:", annotation.get("In Abstract"),
                "| Offsets:", start, end,
                "| Match:", ok,
                "| Text:", repr(snippet[:150]),
            )

        if checked >= 100:
            break

    if checked >= 100:
        break

print("\nPositive spans checked:", checked)
print("Non-empty extracted spans:", matched)

import pandas as pd

from person_b_ei.src.dataset_loader import load_split

records = load_split("data/evidence_inference", "validation")

rows = []

for record in records:
    for annotation in record["annotations"]:
        start = int(annotation["Evidence Start"])
        end = int(annotation["Evidence End"])

        rows.append({
            "prompt_id": record["prompt_id"],
            "doc_id": record["doc_id"],
            "valid_label": annotation["Valid Label"],
            "valid_reasoning": annotation["Valid Reasoning"],
            "start": start,
            "end": end,
            "usable": start >= 0 and end > start
                and end <= len(record["article_text"]),
        })

df = pd.DataFrame(rows)

print("Annotation validity combinations:")
print(pd.crosstab(
    df["valid_label"],
    df["valid_reasoning"],
    dropna=False
))

usable = df[df["usable"]]

print("\nUsable annotation rows:", len(usable))
print("Unique prompt-span pairs:",
      usable.drop_duplicates(["prompt_id", "start", "end"]).shape[0])
print("Prompts with usable evidence:", usable["prompt_id"].nunique())
print("Prompts with multiple distinct evidence spans:",
      (usable.groupby("prompt_id")
       .apply(lambda x: x[["start", "end"]].drop_duplicates().shape[0] > 1)
       .sum()))

print("\nExamples of repeated evidence spans:")
print(
    usable.groupby(["prompt_id", "start", "end"])
    .size()
    .sort_values(ascending=False)
    .head(10)
    .to_string()
)

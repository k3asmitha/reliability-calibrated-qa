
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


LABEL_MAP = {
    "significantly increase": "significantly increased",
    "significantly increased": "significantly increased",
    "significantly decreased": "significantly decreased",
    "no significant difference": "no significant difference",
}

SPLIT_FILES = {
    "train": "train_article_ids.txt",
    "validation": "validation_article_ids.txt",
    "test": "test_article_ids.txt",
}

VALID_LABELS = {
    "significantly increased",
    "no significant difference",
    "significantly decreased",
}


def normalize_pmcid(value):
    """Convert a PMCID to the numeric-string format used by split files."""
    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def stratified_cap(records, max_examples=400, seed=13):
    """
    Return a deterministic, label-stratified sample of records.

    If the number of records is already within the limit, return all records.
    """
    if max_examples <= 0:
        raise ValueError("max_examples must be positive.")

    if len(records) <= max_examples:
        return records

    labels = [record["gold_answer"] for record in records]
    indices = list(range(len(records)))

    selected_indices, _ = train_test_split(
        indices,
        train_size=max_examples,
        random_state=seed,
        stratify=labels,
    )

    selected_set = set(selected_indices)

    # Preserve the original record order.
    return [
        record
        for index, record in enumerate(records)
        if index in selected_set
    ]


def load_split(data_dir, split="train"):
    """
    Load one official Evidence Inference split.

    Returns one record per prompt with a unanimous valid gold label.
    All annotation rows are preserved, including their evidence spans.

    The training split is capped at 400 examples using stratified sampling.
    Validation and test splits are not capped.
    """
    data_dir = Path(data_dir)

    if split not in SPLIT_FILES:
        raise ValueError(
            f"Unknown split '{split}'. Choose from {list(SPLIT_FILES)}."
        )

    annotations_path = data_dir / "annotations_merged.csv"
    prompts_path = data_dir / "prompts_merged.csv"
    split_path = data_dir / "splits" / SPLIT_FILES[split]
    articles_dir = data_dir / "txt_files"

    # Load CSV files.
    annotations = pd.read_csv(
        annotations_path,
        dtype={
            "PromptID": "string",
            "PMCID": "string",
            "UserID": "string",
        },
    )

    prompts = pd.read_csv(
        prompts_path,
        dtype={
            "PromptID": "string",
            "PMCID": "string",
        },
    )

    # Read the official article IDs for the requested split.
    article_ids = {
        normalize_pmcid(line)
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    annotations["PMCID"] = annotations["PMCID"].map(normalize_pmcid)
    prompts["PMCID"] = prompts["PMCID"].map(normalize_pmcid)

    # Select prompts using the official article-level split.
    split_prompts = prompts[
        prompts["PMCID"].isin(article_ids)
    ].copy()

    split_prompt_ids = set(split_prompts["PromptID"])

    # Keep all annotation rows belonging to selected prompts.
    split_annotations = annotations[
        annotations["PromptID"].isin(split_prompt_ids)
    ].copy()

    # Normalize the known spelling variation.
    split_annotations["Label"] = (
        split_annotations["Label"]
        .str.strip()
        .map(lambda label: LABEL_MAP.get(label, label))
    )

    # Only Valid Label=True rows contribute to gold-label voting.
    valid_annotations = split_annotations[
        split_annotations["Valid Label"]
        .astype(str)
        .str.lower()
        .eq("true")
    ].copy()

    records = []

    # Cache article text so each article is read only once.
    article_cache = {}

    for prompt_id in sorted(split_prompt_ids):
        prompt_rows = split_prompts[
            split_prompts["PromptID"] == prompt_id
        ]

        if len(prompt_rows) != 1:
            raise ValueError(
                f"Expected one prompt row for PromptID {prompt_id}; "
                f"found {len(prompt_rows)}."
            )

        prompt = prompt_rows.iloc[0]
        pmcid = prompt["PMCID"]

        prompt_votes = valid_annotations[
            valid_annotations["PromptID"] == prompt_id
        ]

        # Skip prompts without any valid label annotations.
        if prompt_votes.empty:
            continue

        # Each annotator must contribute only one distinct label.
        votes_per_annotator = (
            prompt_votes.groupby("UserID")["Label"].nunique()
        )

        if (votes_per_annotator > 1).any():
            raise ValueError(
                f"Annotator-level label conflict for PromptID {prompt_id}."
            )

        # One vote per unique annotator.
        votes = prompt_votes.groupby("UserID")["Label"].first()

        # Exclude disputed prompts rather than choosing a majority.
        if votes.nunique() != 1:
            continue

        gold_answer = votes.iloc[0]

        if gold_answer not in VALID_LABELS:
            raise ValueError(
                f"Unexpected gold label for PromptID {prompt_id}: "
                f"{gold_answer}"
            )

        # Read each article once and reuse its text for other prompts.
        if pmcid not in article_cache:
            article_path = articles_dir / f"PMC{pmcid}.txt"

            if not article_path.exists():
                raise FileNotFoundError(
                    f"Article text not found for PMCID {pmcid}: "
                    f"{article_path}"
                )

            article_cache[pmcid] = article_path.read_text(
                encoding="utf-8"
            )

        article_text = article_cache[pmcid]

        # Preserve all annotation rows, not just valid-label rows.
        annotation_rows = split_annotations[
            split_annotations["PromptID"] == prompt_id
        ]

        records.append({
            "domain": "evidence_inference",
            "prompt_id": str(prompt_id),
            "doc_id": str(pmcid),
            "question": (
                f"With respect to {prompt['Outcome']}, characterize "
                f"the reported difference between intervention "
                f"({prompt['Intervention']}) and comparator "
                f"({prompt['Comparator']})."
            ),
            "outcome": str(prompt["Outcome"]),
            "intervention": str(prompt["Intervention"]),
            "comparator": str(prompt["Comparator"]),
            "article_text": article_text,
            "gold_answer": gold_answer,
            "annotator_count": int(len(votes)),
            "annotations": annotation_rows.to_dict(orient="records"),
        })

    # Apply the 400-example cap only to training data.
    if split == "train":
        records = stratified_cap(
            records,
            max_examples=400,
            seed=13,
        )

    return records

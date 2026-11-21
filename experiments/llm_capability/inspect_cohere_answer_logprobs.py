"""
Inspect Cohere Command A+ answer-level logprobs.

Purpose
-------
This is a diagnostic experiment, NOT production code.

Goal:
1. Generate a structured FinQA-like answer.
2. Retrieve native token logprobs.
3. Reconstruct the generated text from logprob items.
4. Locate the final JSON "answer" value.
5. Identify the logprob items covering that answer.
6. Calculate:
       mean_answer_logprob
       exp(mean_answer_logprob)

We are NOT locking this confidence formula yet.
The purpose is to inspect whether the mapping is clean and reproducible.
"""

import os
import json
import math
import traceback

import cohere


# ============================================================
# CONFIG
# ============================================================

MODEL = "command-a-plus-05-2026"
API_KEY = os.getenv("COHERE_API_KEY")


# ============================================================
# HELPERS
# ============================================================

def banner(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def get_content_blocks(response):
    return getattr(response.message, "content", []) or []


def get_text(response):
    """
    Extract text content blocks.

    We do not assume content[0] is the final text block.
    """
    blocks = get_content_blocks(response)

    texts = []

    for block in blocks:
        if getattr(block, "type", None) == "text":
            value = getattr(block, "text", None)

            if value:
                texts.append(value)

    return "\n".join(texts).strip()


def get_logprobs(response):
    """
    Return native Cohere logprob items.
    """
    lp = getattr(response, "logprobs", None)

    if lp is None:
        return []

    try:
        return list(lp)
    except Exception:
        return []


def get_item_text(item):
    return getattr(item, "text", None) or ""


def get_item_logprobs(item):
    """
    Return all logprob values associated with this item.

    A Cohere item can contain multiple token IDs / logprobs.
    """
    values = getattr(item, "logprobs", None)

    if values is None:
        return []

    if isinstance(values, (list, tuple)):
        return list(values)

    return [values]


def reconstruct_logprob_text(items):
    """
    Reconstruct text from the text field of each logprob item.
    """
    return "".join(get_item_text(item) for item in items)


def flatten_logprob_tokens(items):
    """
    Flatten Cohere logprob items into individual token records.

    Important:
    One logprob item may contain multiple tokenizer tokens.
    We preserve all of them.

    Since Cohere exposes the combined text for the item but may expose
    multiple token IDs/logprobs, the exact character-level boundary
    between those internal tokens is not always directly available.

    Therefore this function records:
        item_index
        item_text
        token_index
        logprob
    """
    records = []

    for item_index, item in enumerate(items):

        item_text = get_item_text(item)
        values = get_item_logprobs(item)

        for token_index, logprob in enumerate(values):

            records.append(
                {
                    "item_index": item_index,
                    "token_index": token_index,
                    "item_text": item_text,
                    "logprob": float(logprob),
                }
            )

    return records


def find_last_json_object(text):
    """
    Find the last JSON object in generated text.

    This is intentionally conservative.

    We search for candidate '{' positions from right to left and
    attempt json.JSONDecoder().raw_decode().

    This handles cases where the model produces explanatory text
    before the actual JSON object.
    """
    decoder = json.JSONDecoder()

    candidates = []

    for i, char in enumerate(text):
        if char == "{":
            candidates.append(i)

    for start in reversed(candidates):

        candidate = text[start:]

        try:
            obj, end = decoder.raw_decode(candidate)

            if isinstance(obj, dict):
                return {
                    "object": obj,
                    "start": start,
                    "end": start + end,
                    "raw": candidate[:end],
                }

        except json.JSONDecodeError:
            continue

    return None


def locate_answer_span(json_text, answer):
    """
    Locate the answer value inside the JSON text.

    Example:

        {"answer":"20%","evidence":"..."}

    answer:
        20%

    returns the character span corresponding to:
        20%

    This is a diagnostic locator only.
    """
    if not answer:
        return None

    # Prefer the exact quoted answer value.
    quoted = json.dumps(str(answer), ensure_ascii=False)

    start = json_text.find(quoted)

    if start >= 0:
        value_start = start
        value_end = start + len(quoted)

        return {
            "start": value_start,
            "end": value_end,
            "matched_text": json_text[value_start:value_end],
            "match_type": "quoted_value",
        }

    # Fallback: search for the raw answer.
    start = json_text.find(str(answer))

    if start >= 0:
        return {
            "start": start,
            "end": start + len(str(answer)),
            "matched_text": json_text[start:start + len(str(answer))],
            "match_type": "raw_value",
        }

    return None


def map_items_to_reconstructed_text(items):
    """
    Create character spans for each logprob item.

    Example:

        item 0 -> chars 0:4
        item 1 -> chars 4:10
        ...

    This is useful because Cohere's returned logprob item has a text
    field, allowing us to determine which generated-text items overlap
    the JSON answer span.
    """
    mappings = []

    cursor = 0

    for item_index, item in enumerate(items):

        text = get_item_text(item)
        start = cursor
        end = cursor + len(text)

        mappings.append(
            {
                "item_index": item_index,
                "text": text,
                "start": start,
                "end": end,
                "logprobs": get_item_logprobs(item),
            }
        )

        cursor = end

    return mappings


def overlapping_items(mappings, span_start, span_end):
    """
    Return logprob items whose text spans overlap the target span.
    """
    selected = []

    for mapping in mappings:

        if mapping["end"] <= span_start:
            continue

        if mapping["start"] >= span_end:
            continue

        selected.append(mapping)

    return selected


def summarize_selected_items(selected):
    """
    Print selected answer-related logprob items.
    """
    print()
    print("ANSWER-RELATED LOGPROB ITEMS")
    print("-" * 80)

    if not selected:
        print("[NONE]")
        return

    for mapping in selected:

        print(
            f"item={mapping['item_index']:>3} "
            f"span={mapping['start']:>4}:{mapping['end']:<4} "
            f"text={mapping['text']!r}"
        )

        print(
            f"      logprobs={mapping['logprobs']}"
        )


def collect_selected_logprobs(selected):
    """
    Collect all token-level logprobs from selected items.
    """
    values = []

    for mapping in selected:
        values.extend(mapping["logprobs"])

    return values


def safe_exp(value):
    try:
        return math.exp(value)
    except OverflowError:
        return float("inf")


# ============================================================
# PRECHECK
# ============================================================

banner("COHERE ANSWER-LEVEL LOGPROB INSPECTION")

print(f"[INFO] Model: {MODEL}")

if not API_KEY:
    print("[FAIL] COHERE_API_KEY not found.")
    raise SystemExit(1)

print("[OK] API key found.")

try:
    client = cohere.ClientV2(api_key=API_KEY)
    print("[OK] ClientV2 created.")
except Exception as e:
    print("[FAIL] Client creation failed.")
    print(type(e).__name__, e)
    raise SystemExit(1)


# ============================================================
# SCHEMA
# ============================================================

schema = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string"
        },
        "evidence": {
            "type": "string"
        },
        "reasoning": {
            "type": "string"
        }
    },
    "required": [
        "answer",
        "evidence",
        "reasoning"
    ]
}


# ============================================================
# FINQA-LIKE QUESTION
# ============================================================

question = """
A company reported revenue of $500 million in 2023
and $600 million in 2024.

What was the percentage increase in revenue from 2023 to 2024?
"""


# ============================================================
# SINGLE MODEL REQUEST
# ============================================================

banner("MODEL REQUEST")

try:

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer financial numerical questions. "
                    "Use only the information provided. "
                    "Return the requested answer as JSON."
                )
            },
            {
                "role": "user",
                "content": (
                    question
                    + "\n\n"
                    "Return exactly these fields: "
                    "answer, evidence, reasoning."
                )
            }
        ],
        response_format={
            "type": "json_object",
            "schema": schema,
        },
        logprobs=True,
        thinking={
            "type": "disabled"
        },
        temperature=0,
        max_tokens=400,
    )

    print("[OK] Model request succeeded.")

except Exception as e:

    print("[FAIL] Model request failed.")
    print(type(e).__name__, e)
    traceback.print_exc()
    raise SystemExit(1)


# ============================================================
# EXTRACT RESPONSE
# ============================================================

banner("FULL GENERATED TEXT")

generated_text = get_text(response)

print(generated_text)


# ============================================================
# EXTRACT LOGPROBS
# ============================================================

items = get_logprobs(response)

print()
print("=" * 80)
print("LOGPROB INFORMATION")
print("=" * 80)

print(f"[INFO] Number of logprob items: {len(items)}")

if not items:

    print("[FAIL] No native logprobs returned.")
    raise SystemExit(1)

print("[OK] Native logprobs available.")


# ============================================================
# RECONSTRUCT TEXT FROM LOGPROB ITEMS
# ============================================================

banner("RECONSTRUCTED LOGPROB TEXT")

reconstructed_text = reconstruct_logprob_text(items)

print(reconstructed_text)

print()
print(
    f"[INFO] Generated text length:      {len(generated_text)} characters"
)

print(
    f"[INFO] Reconstructed text length:  {len(reconstructed_text)} characters"
)


# ============================================================
# COMPARE GENERATED TEXT VS LOGPROB TEXT
# ============================================================

banner("TEXT RECONSTRUCTION CHECK")

if generated_text == reconstructed_text:

    print("[OK] Generated text exactly matches reconstructed logprob text.")

else:

    print("[WARN] Generated text does NOT exactly match reconstructed logprob text.")

    print()
    print("Generated text prefix:")
    print(repr(generated_text[:500]))

    print()
    print("Reconstructed text prefix:")
    print(repr(reconstructed_text[:500]))

    # Find first mismatch.
    mismatch = None

    limit = min(len(generated_text), len(reconstructed_text))

    for i in range(limit):

        if generated_text[i] != reconstructed_text[i]:
            mismatch = i
            break

    if mismatch is None:

        mismatch = limit

    print()
    print(f"[INFO] First mismatch position: {mismatch}")

    print(
        "[INFO] This matters because answer-to-logprob alignment "
        "may require additional handling."
    )


# ============================================================
# PARSE JSON
# ============================================================

banner("JSON EXTRACTION")

json_result = find_last_json_object(generated_text)

if json_result is None:

    print("[FAIL] Could not locate a valid JSON object.")
    raise SystemExit(1)

parsed = json_result["object"]

print("[OK] JSON object located.")

print()
print("PARSED JSON:")
print(json.dumps(parsed, indent=2, ensure_ascii=False))

answer = parsed.get("answer")

print()
print(f"[INFO] Parsed answer: {answer!r}")

if answer is None:

    print("[FAIL] JSON object does not contain an 'answer' field.")
    raise SystemExit(1)


# ============================================================
# LOCATE JSON OBJECT IN GENERATED TEXT
# ============================================================

banner("JSON OBJECT SPAN")

json_start = json_result["start"]
json_end = json_result["end"]
json_text = json_result["raw"]

print(f"[INFO] JSON start: {json_start}")
print(f"[INFO] JSON end:   {json_end}")
print(f"[INFO] JSON length: {len(json_text)}")

print()
print("JSON TEXT:")
print(json_text)


# ============================================================
# LOCATE ANSWER VALUE
# ============================================================

banner("ANSWER SPAN")

answer_span = locate_answer_span(json_text, answer)

if answer_span is None:

    print("[FAIL] Could not locate answer value inside JSON.")
    raise SystemExit(1)

print(f"[OK] Answer located using: {answer_span['match_type']}")

print(f"[INFO] Answer span inside JSON:")
print(f"       {answer_span['start']}:{answer_span['end']}")

print()
print(f"[INFO] Matched text: {answer_span['matched_text']!r}")


# Convert JSON-relative span to full generated-text coordinates.

answer_global_start = json_start + answer_span["start"]
answer_global_end = json_start + answer_span["end"]

print()
print("GLOBAL GENERATED-TEXT SPAN")
print(f"start = {answer_global_start}")
print(f"end   = {answer_global_end}")

print()
print("GLOBAL ANSWER TEXT:")
print(repr(generated_text[answer_global_start:answer_global_end]))


# ============================================================
# MAP LOGPROB ITEMS TO CHARACTER SPANS
# ============================================================

banner("LOGPROB ITEM → TEXT ALIGNMENT")

mappings = map_items_to_reconstructed_text(items)

selected = overlapping_items(
    mappings,
    answer_global_start,
    answer_global_end,
)

print(
    f"[INFO] Number of logprob items overlapping answer span: "
    f"{len(selected)}"
)

summarize_selected_items(selected)


# ============================================================
# COLLECT ANSWER LOGPROBS
# ============================================================

banner("ANSWER LOGPROB VALUES")

answer_logprobs = collect_selected_logprobs(selected)

if not answer_logprobs:

    print("[FAIL] No answer-related logprob values were identified.")
    raise SystemExit(1)

print(f"[INFO] Number of answer-related logprob values: {len(answer_logprobs)}")

for i, value in enumerate(answer_logprobs):

    print(
        f"token_logprob[{i}] = {value}"
    )


# ============================================================
# PRELIMINARY CONFIDENCE CALCULATION
# ============================================================

banner("PRELIMINARY ANSWER CONFIDENCE")

mean_answer_logprob = sum(answer_logprobs) / len(answer_logprobs)

raw_confidence = safe_exp(mean_answer_logprob)

print(
    "Mean answer logprob:"
)

print(
    f"    {mean_answer_logprob}"
)

print()
print(
    "exp(mean answer logprob):"
)

print(
    f"    {raw_confidence}"
)

print()
print(
    "[IMPORTANT] This is a diagnostic calculation only."
)

print(
    "We have NOT yet locked this as the project's final "
    "raw-confidence definition."
)


# ============================================================
# FINAL DIAGNOSTIC SUMMARY
# ============================================================

banner("DIAGNOSTIC SUMMARY")

print(
    f"[1] Model request succeeded:              YES"
)

print(
    f"[2] Structured JSON located:              YES"
)

print(
    f"[3] Native logprobs returned:              YES"
)

print(
    f"[4] Logprob text reconstructed:            "
    f"{'EXACT' if generated_text == reconstructed_text else 'NOT EXACT'}"
)

print(
    f"[5] Answer located in JSON:                YES"
)

print(
    f"[6] Answer-related logprob items found:   "
    f"{len(selected)}"
)

print(
    f"[7] Answer logprob values found:           "
    f"{len(answer_logprobs)}"
)

print()
print(
    "NEXT RESEARCH DECISION:"
)

print(
    "Inspect whether the answer-to-logprob alignment is clean enough "
    "to justify an answer-level raw confidence statistic."
)

print()
print(
    "DO NOT modify the production pipeline yet."
)
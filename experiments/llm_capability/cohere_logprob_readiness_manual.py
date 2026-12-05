"""
FINAL COHERE LOGPROB READINESS TEST

Tests:
1. Basic generation
2. Structured JSON
3. Native logprobs
4. Structured JSON + logprobs
5. FinQA-like numerical reasoning
6. Identification of TEXT vs THINKING blocks
7. Inspection of answer-related logprob tokens

This file does NOT calculate the final research confidence score.
"""

import os
import json
import traceback
import cohere


MODEL = "command-a-plus-05-2026"
API_KEY = os.getenv("COHERE_API_KEY")


# ============================================================
# HELPERS
# ============================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def get_content_blocks(response):
    """
    Return all response.message.content blocks.
    """
    return getattr(response.message, "content", []) or []


def get_text(response):
    """
    Extract ONLY final text blocks.

    Command A+ may return:
        thinking
        text

    We must not assume content[0] is text.
    """
    blocks = get_content_blocks(response)

    texts = []

    for block in blocks:
        block_type = getattr(block, "type", None)

        if block_type == "text":
            value = getattr(block, "text", None)

            if value:
                texts.append(value)

    return "\n".join(texts).strip()


def get_thinking_blocks(response):
    """
    Count / inspect thinking blocks without printing
    potentially large internal reasoning.
    """
    blocks = get_content_blocks(response)

    thinking = []

    for block in blocks:
        if getattr(block, "type", None) == "thinking":
            thinking.append(block)

    return thinking


def get_logprobs(response):
    return getattr(response, "logprobs", None)


def logprob_items(response):
    """
    Return logprob items as a Python list.
    """
    lp = get_logprobs(response)

    if lp is None:
        return []

    if isinstance(lp, list):
        return lp

    try:
        return list(lp)
    except Exception:
        return []


def item_to_dict(item):
    """
    Convert a Cohere logprob object into a simple dictionary.
    """
    return {
        "text": getattr(item, "text", None),
        "token_ids": getattr(item, "token_ids", None),
        "logprobs": getattr(item, "logprobs", None),
    }


def print_response_summary(response):
    blocks = get_content_blocks(response)
    thinking = get_thinking_blocks(response)
    text = get_text(response)

    print(f"[INFO] Content blocks: {len(blocks)}")
    print(f"[INFO] Thinking blocks: {len(thinking)}")
    print(f"[INFO] Text blocks: {sum(getattr(b, 'type', None) == 'text' for b in blocks)}")

    print()
    print("FINAL TEXT:")
    print(text if text else "[NO TEXT BLOCK FOUND]")


# ============================================================
# PRECHECK
# ============================================================

banner("COHERE COMMAND A+ — FINAL LOGPROB READINESS TEST")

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
# TEST 1 — BASIC GENERATION
# ============================================================

banner("TEST 1 — BASIC GENERATION")

try:

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "Reply with exactly: COHERE_CONNECTION_OK"
            }
        ],
        thinking={
            "type": "disabled"
        },
        temperature=0,
        max_tokens=30,
    )

    print("[OK] API request succeeded.")

    print_response_summary(response)

except Exception as e:

    print("[FAIL] Basic generation failed.")
    print(type(e).__name__, e)
    traceback.print_exc()


# ============================================================
# TEST 2 — STRUCTURED JSON
# ============================================================

banner("TEST 2 — STRUCTURED JSON")

try:

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Generate a JSON object with exactly these fields: "
                    "answer, evidence, reasoning. "
                    "Question: Revenue increased from 100 to 120. "
                    "What is the percentage increase?"
                )
            }
        ],
        response_format={
            "type": "json_object",
            "schema": schema,
        },
        thinking={
            "type": "disabled"
        },
        temperature=0,
        max_tokens=300,
    )

    text = get_text(response)

    print("[OK] Structured-output request succeeded.")
    print()
    print("Structured response:")
    print(text)

    parsed = json.loads(text)

    required = {
        "answer",
        "evidence",
        "reasoning"
    }

    if required.issubset(parsed.keys()):

        print()
        print("[OK] JSON parsed successfully.")
        print("[OK] Required fields present.")

    else:

        print()
        print("[FAIL] Required fields missing.")
        print(parsed)

except Exception as e:

    print("[FAIL] Structured JSON test failed.")
    print(type(e).__name__, e)
    traceback.print_exc()


# ============================================================
# TEST 3 — NATIVE LOGPROBS
# ============================================================

banner("TEST 3 — NATIVE LOGPROBS")

try:

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Answer with one short sentence. "
                    "What is 25 percent of 200?"
                )
            }
        ],
        logprobs=True,
        thinking={
            "type": "disabled"
        },
        temperature=0,
        max_tokens=100,
    )

    text = get_text(response)
    items = logprob_items(response)

    print("[OK] Logprob request succeeded.")

    print()
    print("FINAL ANSWER:")
    print(text)

    print()
    print(f"[INFO] Number of logprob items: {len(items)}")

    if items:

        print()
        print("FIRST 15 LOGPROB ITEMS:")

        for item in items[:15]:

            print(
                f"text={getattr(item, 'text', None)!r} "
                f"logprobs={getattr(item, 'logprobs', None)}"
            )

        print()
        print("[OK] Native token logprobs confirmed.")

    else:

        print("[FAIL] No logprob items returned.")

except Exception as e:

    print("[FAIL] Native logprob test failed.")
    print(type(e).__name__, e)
    traceback.print_exc()


# ============================================================
# TEST 4 — STRUCTURED JSON + LOGPROBS
# ============================================================

banner("TEST 4 — STRUCTURED JSON + LOGPROBS")

try:

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Generate a JSON object with exactly these fields: "
                    "answer, evidence, reasoning.\n\n"
                    "Question: Revenue increased from 100 to 120. "
                    "What is the percentage increase?"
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
        max_tokens=300,
    )

    text = get_text(response)
    items = logprob_items(response)

    print("[OK] Combined request succeeded.")

    print()
    print("FINAL STRUCTURED RESPONSE:")
    print(text)

    parsed = json.loads(text)

    print()
    print("[OK] JSON parsing succeeded.")
    print("[OK] Fields:", list(parsed.keys()))

    print()
    print(f"[INFO] Logprob items returned: {len(items)}")

    if items:

        print("[OK] STRUCTURED OUTPUT + LOGPROBS WORK TOGETHER.")

    else:

        print("[FAIL] Structured output worked, but logprobs missing.")

except Exception as e:

    print("[FAIL] Combined structured + logprob test failed.")
    print(type(e).__name__, e)
    traceback.print_exc()


# ============================================================
# TEST 5 — FINQA-LIKE TASK
# ============================================================

banner("TEST 5 — FINQA-LIKE NUMERICAL REASONING")

question = """
A company reported revenue of $500 million in 2023
and $600 million in 2024.

What was the percentage increase in revenue from 2023 to 2024?
"""

try:

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer financial numerical questions. "
                    "Use only the information provided. "
                    "Return the result as JSON."
                )
            },
            {
                "role": "user",
                "content": (
                    question
                    + "\n\nReturn exactly these fields: "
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

    text = get_text(response)
    items = logprob_items(response)

    print("[OK] FinQA-like request succeeded.")

    print()
    print("MODEL OUTPUT:")
    print(text)

    parsed = json.loads(text)

    print()
    print("PARSED ANSWER:")
    print(parsed["answer"])

    print()
    print(f"[INFO] Logprob items: {len(items)}")

    if items:

        print("[OK] FinQA-like answer has native logprobs.")

    else:

        print("[FAIL] No logprobs returned.")

except Exception as e:

    print("[FAIL] FinQA-like test failed.")
    print(type(e).__name__, e)
    traceback.print_exc()


# ============================================================
# FINAL DECISION
# ============================================================

banner("FINAL DECISION")

print("""
Cohere Command A+ candidate status:

API access
    -> must succeed

Structured JSON
    -> must succeed

Native logprobs
    -> must succeed

Structured JSON + native logprobs
    -> CRITICAL

FinQA-like numerical reasoning
    -> must succeed

If all five succeed:

    >>> COHERE IS READY FOR THE NEXT RESEARCH STAGE <<<

The next stage is NOT production implementation yet.

We will inspect the token-level logprobs and define
a defensible raw-confidence statistic for the ANSWER,
rather than averaging confidence over the entire response.
""")
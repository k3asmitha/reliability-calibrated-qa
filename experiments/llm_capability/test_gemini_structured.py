import os
import sys

from google import genai
from google.genai import types
from pydantic import BaseModel


MODEL = "gemini-2.5-flash"


class ExtractionResult(BaseModel):
    answer: str
    evidence: str
    reasoning: str


def main():
    print("=" * 70)
    print("GEMINI STRUCTURED OUTPUT TEST")
    print("=" * 70)

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("[FAIL] GEMINI_API_KEY not found.")
        sys.exit(1)

    try:
        client = genai.Client(api_key=api_key)

        prompt = """
You are extracting information for a financial QA system.

Question:
What is the revenue growth rate?

Evidence:
Revenue increased from $100 million in 2020 to $120 million in 2021.

Return the requested structured fields.
"""

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                response_schema=ExtractionResult,
            ),
        )

        print("[OK] API request succeeded")
        print()
        print("Raw response:")
        print(response.text)
        print()

        result = ExtractionResult.model_validate_json(response.text)

        print("[OK] JSON schema validation succeeded")
        print()
        print("Parsed result:")
        print(result)

    except Exception as e:
        print("[FAIL] Structured output test failed")
        print("Error type:", type(e).__name__)
        print("Error:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
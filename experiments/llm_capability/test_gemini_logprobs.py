import os
import sys

from google import genai
from google.genai import types


MODEL = "gemini-2.5-flash-lite"


def main():
    print("=" * 70)
    print("GEMINI LOGPROB TEST")
    print("=" * 70)

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("[FAIL] GEMINI_API_KEY not found.")
        sys.exit(1)

    try:
        client = genai.Client(api_key=api_key)

        prompt = """
Answer this simple numerical question.

Revenue increased from 100 million to 120 million.

What is the percentage increase?

Give only the numerical answer and percent sign.
"""

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=50,
                response_logprobs=True,
                logprobs=5,
            ),
        )

        print("[OK] API request succeeded")
        print()
        print("Model answer:")
        print(response.text)
        print()

        candidate = response.candidates[0]

        print("Average log probability:")
        print(candidate.avg_logprobs)
        print()

        if candidate.logprobs_result is None:
            print("[FAIL] No logprobs_result returned.")
            print()
            print("This means the model/API path did not provide")
            print("the confidence signal we need.")
            sys.exit(2)

        print("[OK] logprobs_result returned")
        print()

        print("Logprob object:")
        print(candidate.logprobs_result)

        print()
        print("=" * 70)
        print("LOGPROB CAPABILITY TEST PASSED")
        print("=" * 70)

    except Exception as e:
        print()
        print("[FAIL] Logprob test failed")
        print()
        print("Error type:", type(e).__name__)
        print("Error:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
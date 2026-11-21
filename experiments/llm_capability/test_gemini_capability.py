import os
import sys

from google import genai


MODEL = "gemini-2.5-flash"


def main():
    print("=" * 70)
    print("GEMINI API BASIC CAPABILITY TEST")
    print("=" * 70)

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("[FAIL] GEMINI_API_KEY environment variable not found.")
        print()
        print("Set it first:")
        print("  set GEMINI_API_KEY=YOUR_KEY")
        sys.exit(1)

    print("[OK] API key found")
    print(f"[INFO] Testing model: {MODEL}")

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=MODEL,
            contents="Reply with exactly: GEMINI_CONNECTION_OK",
        )

        print()
        print("[OK] API request succeeded")
        print()
        print("Model response:")
        print(response.text)

    except Exception as e:
        print()
        print("[FAIL] Gemini API request failed")
        print()
        print("Error type:", type(e).__name__)
        print("Error:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
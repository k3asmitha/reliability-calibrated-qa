"""
Fixed version. The previous script guessed model names from docs, which are
stale/account-gated. This one asks YOUR account what it actually has access
to, then tests logprobs against real chat-capable models from that list.

Run: GROQ_API_KEY=your_key python person_a_finqa/test_groq_discover.py
"""
import os
import sys

try:
    from groq import Groq
except ImportError:
    print("Run: pip install groq")
    sys.exit(1)

API_KEY = os.environ.get("GROQ_API_KEY")
if not API_KEY:
    print("Set GROQ_API_KEY environment variable first.")
    sys.exit(1)

client = Groq(api_key=API_KEY)

print("Fetching models your account actually has access to...")
models_response = client.models.list()
all_model_ids = [m.id for m in models_response.data]
print(f"\nFound {len(all_model_ids)} models:")
for mid in all_model_ids:
    print(f"  {mid}")

# Filter out non-chat models (whisper = speech, guard/safeguard = moderation,
# tts = text-to-speech) — we only want chat-completion-capable models.
exclude_keywords = ["whisper", "guard", "tts", "playai"]
chat_candidates = [m for m in all_model_ids
                    if not any(kw in m.lower() for kw in exclude_keywords)]

print(f"\nTesting logprobs on {len(chat_candidates)} chat-capable candidates:")

TEST_PROMPT = (
    "Question: Revenue was $120M in 2023, up from $100M in 2022. "
    "What was the percentage increase? Answer with just the number, as a decimal "
    "(e.g. 0.20), nothing else."
)

working_models = []

for model in chat_candidates:
    print(f"\n{'='*50}\n{model}\n{'='*50}")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": TEST_PROMPT}],
            temperature=0.0,
            max_tokens=20,
            logprobs=True,
            top_logprobs=3,
        )
        choice = response.choices[0]
        print(f"Answer: {choice.message.content.strip()}")
        if choice.logprobs is not None and choice.logprobs.content:
            print("LOGPROBS OK:")
            for tok in choice.logprobs.content[:3]:
                print(f"  token={tok.token!r} logprob={tok.logprob:.4f}")
            working_models.append(model)
        else:
            print("Response OK but no logprobs returned for this model.")
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")

print(f"\n{'='*50}\nSUMMARY\n{'='*50}")
print(f"Models with working logprobs: {working_models if working_models else 'NONE'}")
print("\nCheck your real rate limits at: console.groq.com/settings/limits")
print("(per-model, resets daily — this page is ground truth, not any blog)")
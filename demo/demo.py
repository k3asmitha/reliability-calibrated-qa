"""
Non-negotiable demo. Exists from Week 1. Can be ugly. Cannot be absent.
Extend this same file weekly as real components come online — do not
write a second demo later, this IS the demo through Week 8.

Week 1: hardcoded toy example, no real retrieval/model calls.
Week 2+: swap each hardcoded stage for the real module as it's built.
"""


def run_demo(question: str):
    print(f"QUESTION: {question}\n")

    # --- Stage 1: Retrieval (hardcoded Week 1, swap for retrieval/bm25.py in Week 2) ---
    evidence = [{"doc_id": "toy_doc_1", "text": "Revenue was $120M in 2023, up from $100M in 2022.",
                 "span": [0, 55], "sim_score": 0.91}]
    print("EVIDENCE:")
    for e in evidence:
        print(f"  [{e['doc_id']}] {e['text']} (score={e['sim_score']})")

    # --- Stage 2: Extraction + decision (hardcoded Week 1) ---
    decision = {"type": "arithmetic", "operation": "percentage_increase", "final_answer": "20%"}
    print(f"\nDECISION: {decision['operation']} -> {decision['final_answer']}")

    # --- Stage 3: Verification checklist (hardcoded Week 1) ---
    verification = {
        "entity_match": True, "unit_match": True,
        "temporal_match": True, "nli_entailment": 0.87, "decision_match": True,
    }
    print("\nVERIFICATION:")
    for k, v in verification.items():
        print(f"  {k}: {v}")

    # --- Stage 4: Confidence + answer/abstain ---
    raw_confidence = 0.87
    tau = 0.5  # placeholder until Week 5 freeze
    decision_str = "ANSWER" if raw_confidence >= tau else "ABSTAIN"
    print(f"\nCONFIDENCE: {raw_confidence} (tau={tau}, placeholder pre-Week-5)")
    print(f"FINAL: {decision_str} -> {decision['final_answer']}")


if __name__ == "__main__":
    run_demo("What was the percentage increase in revenue from 2022 to 2023?")

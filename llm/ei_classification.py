
"""Evidence Inference classification using Cohere Command A+.

This module reuses the generic Cohere execution, caching, budget,
and answer-token logprob alignment infrastructure from llm.extraction.
It does not use the FinQA numerical extraction prompt or schema.
"""

from llm.extraction import _run


VALID_LABELS = {
    "significantly increased",
    "significantly decreased",
    "no significant difference",
}

INSUFFICIENT_EVIDENCE = "insufficient evidence"

SCHEMA_EI = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "reasoning": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["evidence", "reasoning", "answer"],
}

REQUIRED_EI = ("evidence", "reasoning", "answer")

SYSTEM_PROMPT_EI = (
    "You are an evidence inference classifier. "
    "Classify the reported effect of an intervention compared with "
    "a comparator for a specified clinical outcome. "
    "Use only the supplied evidence passages. "
    "Do not use outside knowledge or assume missing results. "
    "Return exactly one JSON object."
)

USER_TEMPLATE_EI = """
Clinical question:
{question}

Outcome: {outcome}
Intervention: {intervention}
Comparator: {comparator}

Retrieved evidence passages:
{passages}

Classify the reported difference between the intervention and comparator
for the specified outcome.

Allowed answer labels (use exactly one):
- significantly increased
- significantly decreased
- no significant difference
- insufficient evidence

Instructions:
1. Use only the retrieved passages above.
2. Verify that the evidence concerns the specified outcome and directly
   compares the specified intervention with the specified comparator.
3. Classify the direction of the outcome as named in the question, not
   whether the result is clinically desirable.
4. If the named outcome is improvement, greater improvement means
   significantly increased improvement. A decrease in an underlying
   symptom or disability score can represent increased improvement.
5. If the named outcome is a raw measurement or score, classify the
   direction of that measurement itself. Do not reverse its direction
   based on whether lower values are clinically beneficial.
6. Use the study's explicit outcome definition where available. If it is
   unclear whether the question refers to improvement or a raw score,
   answer "insufficient evidence" rather than guessing.
7. Prefer direct between-group comparisons. Do not substitute within-group
   pre/post changes for intervention-versus-comparator differences.
8. Do not infer statistical significance from numerical differences alone.
9. Use the timepoint specified in the question. If no timepoint is
   specified and materially conflicting between-group results occur
   across timepoints, do not select one arbitrarily; answer
   "insufficient evidence".
10. If the relevant comparison, outcome direction, or significance cannot
    be established, answer "insufficient evidence".
11. Identify supporting passage IDs in evidence and explain the direction
    mapping in reasoning.
12. Do not include a confidence score.

Return exactly these JSON fields:
- evidence: string
- reasoning: string
- answer: one allowed label
"""


def _incomplete(reason, **extra):
    """Return an incomplete prediction while preserving supplied diagnostics."""
    return {
        "answer": None,
        "evidence": "",
        "reasoning": "",
        "raw_confidence": None,
        "confidence_method": "logprob",
        "prediction_status": "incomplete",
        "incomplete_reason": reason,
        **extra,
    }


def classify_evidence_packet(packet, dry_run=False):
    """Classify one gold-free EI evidence packet."""

    if not isinstance(packet, dict):
        raise TypeError("packet must be a dictionary")

    question = packet.get("question")
    ico = packet.get("ico") or {}
    retrieval = packet.get("retrieval") or {}
    passages = retrieval.get("passages") or []

    if not question or not all(
        ico.get(key) for key in ("outcome", "intervention", "comparator")
    ):
        return _incomplete("missing_question_or_ico")

    if not passages:
        return _incomplete("no_retrieved_passages")

    formatted_passages = "\n\n".join(
        f"[{p['passage_id']}] {p['text']}"
        for p in passages
        if p.get("passage_id") and p.get("text")
    )

    if not formatted_passages:
        return _incomplete("insufficient_evidence")

    user_message = USER_TEMPLATE_EI.format(
        question=question,
        outcome=ico["outcome"],
        intervention=ico["intervention"],
        comparator=ico["comparator"],
        passages=formatted_passages,
    )

    if dry_run:
        return {
            "answer": None,
            "evidence": "",
            "reasoning": "[dry_run]",
            "raw_confidence": None,
            "confidence_method": "logprob",
            "prediction_status": "dry_run",
            "dry_run": True,
        }

    prompt_id = packet.get("prompt_id", "unknown")

    result = _run(
        SYSTEM_PROMPT_EI,
        user_message,
        SCHEMA_EI,
        REQUIRED_EI,
        cache_key=f"ei:{prompt_id}",
    )

    answer = str(result.get("answer", "")).strip().lower()

    # Invalid labels remain incomplete. Preserve model diagnostics.
    if answer not in VALID_LABELS | {INSUFFICIENT_EVIDENCE}:
        return {
            **result,
            "answer": None,
            "prediction_status": "incomplete",
            "incomplete_reason": "invalid_classification_label",
            "model_answer": answer,
        }

    # Insufficient evidence remains incomplete, but retain the model's
    # confidence and execution diagnostics for error analysis.
    if answer == INSUFFICIENT_EVIDENCE:
        return {
            **result,
            "answer": None,
            "prediction_status": "incomplete",
            "incomplete_reason": "insufficient_evidence",
            "model_answer": answer,
        }

    return {
        **result,
        "answer": answer,
        "prediction_status": "complete",
        "incomplete_reason": None,
    }

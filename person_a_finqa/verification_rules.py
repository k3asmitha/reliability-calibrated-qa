"""
Person A. Produces entity_match, unit_match, temporal_match for
schema_v2's `verification` block. Independent of retrieval method and LLM
choice — safe to finalize now, before those NULLs resolve.

Design note: FinQA's own gold programs reference table rows by their exact
row-label string (row[0]), and numeric args either come from the row or are
literal numbers already scaled/signed in the source table/text. So "entity"
here means "the row-label string used to pull the operand," not a free-form
NER concept — keep it that literal, don't over-engineer NLP-style entity
matching for a task that's really about label-string lookup.
"""
from typing import Optional


def entity_match(predicted_entity: str, table: list) -> bool:
    """
    Checks predicted_entity is an actual row label in this example's table
    (case-insensitive, whitespace-normalized). Use this to catch the most
    common table_* failure mode: model invents a plausible-sounding label
    that isn't actually a row in the table.
    """
    if not table:
        return False
    row_labels = {row[0].strip().lower() for row in table if row}
    return predicted_entity.strip().lower() in row_labels


def unit_match(predicted_unit: Optional[str], expected_unit: Optional[str]) -> bool:
    """
    FinQA doesn't carry an explicit 'unit' field in the raw schema — units
    live implicitly in table headers / surrounding text (e.g. "$ in millions").
    This function expects YOU to have extracted expected_unit during your
    own fact-extraction step (Week 2), not pulled it from FinQA directly.
    Treat percentage vs. decimal (0.2 vs 20%) as a unit mismatch, not a
    value mismatch — they're numerically different representations of the
    same magnitude and your extraction step should normalize before this
    check ever runs.
    """
    if predicted_unit is None or expected_unit is None:
        return False
    return predicted_unit.strip().lower() == expected_unit.strip().lower()


def temporal_match(predicted_time: Optional[str], expected_time: Optional[str]) -> bool:
    """
    FinQA questions frequently reference two adjacent fiscal years (e.g.
    "from 2006 to 2007"). A common failure mode is picking the right row
    but the wrong YEAR COLUMN. Keep this check strict — exact string match
    on the extracted year/period — and rely on your extraction step to have
    pulled the right one, not on fuzzy matching here masking a real error.
    """
    if predicted_time is None or expected_time is None:
        return False
    return predicted_time.strip() == expected_time.strip()


def full_verification(predicted_facts: list, table: list) -> dict:
    """
    predicted_facts: list of dicts matching schema_v2's `facts` array
                      (entity, value, unit, time) — YOUR pipeline's output,
                      not FinQA's.
    table: the example's original table field.

    Returns the three boolean checks. decision_match is NOT computed here —
    that's arithmetic_check.py, deliberately kept separate since it needs
    the full program + gold exe_ans, not just extracted facts.
    """
    results = []
    for fact in predicted_facts:
        results.append({
            "entity": fact.get("entity"),
            "entity_match": entity_match(fact.get("entity", ""), table),
            # unit_match / temporal_match need an "expected" side you'll
            # wire in once your extraction step (Week 2) produces it —
            # placeholder False here is intentional, not a bug:
            "unit_match": None,     # fill in once extraction.py exists
            "temporal_match": None,  # fill in once extraction.py exists
        })
    return {"per_fact": results,
            "all_entities_matched": all(r["entity_match"] for r in results) if results else False}
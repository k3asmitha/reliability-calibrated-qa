
import re


UNIT_PATTERNS = [
    r"%", r"\bmmhg\b", r"\bmg/dl\b", r"\bmmol/l\b",
    r"\bumol/l\b", r"\bkg/m2\b", r"\bbmi\b",
    r"\bbeats/min\b", r"\bbpm\b", r"\bml/min\b",
    r"\bmg/kg\b", r"\bng/ml\b", r"\bpg/ml\b",
]

TIME_PATTERNS = [
    r"\b(?:at|after|before|within|over|for)\s+\d+\s+"
    r"(?:hours?|days?|weeks?|months?|years?)\b",
    r"\b(?:baseline|follow[- ]?up|post[- ]?treatment|"
    r"long[- ]?term|short[- ]?term)\b",
]

# Negation or lack-of-significance phrases that invalidate a
# positive directional classification when they modify its claim.
DIRECTION_NEGATION_PATTERNS = [
    r"\bnot\b",
    r"\bno\b",
    r"\bnever\b",
    r"\bneither\b",
    r"\bwithout\b",
    r"\bnon[- ]?significant\b",
    r"\bnonsignificant\b",
    r"\bfailed to\b",
    r"\bdid not\b",
    r"\bwas not\b",
    r"\bwere not\b",
    r"\bdoes not\b",
    r"\bdo not\b",
    r"\bnot statistically\b",
    r"\bnot significantly\b",
]


def _normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def extract_cited_passage_ids(evidence_text):
    return list(dict.fromkeys(
        re.findall(r"\bP(\d+)\b", str(evidence_text), flags=re.IGNORECASE)
    ))


def verify_entity_match(ico, cited_passages):
    combined = _normalize(" ".join(cited_passages))

    required = [
        ico.get("outcome", ""),
        ico.get("intervention", ""),
        ico.get("comparator", ""),
    ]

    if not combined or not all(str(value).strip() for value in required):
        return None

    return all(_normalize(value) in combined for value in required)


def _verify_explicit_requirements(source, evidence, patterns):
    required_patterns = [
        pattern
        for pattern in patterns
        if re.search(pattern, source, flags=re.IGNORECASE)
    ]

    if not required_patterns:
        return 1

    return int(all(
        re.search(pattern, evidence, flags=re.IGNORECASE)
        for pattern in required_patterns
    ))


def verify_unit_match(ico, cited_passages):
    source = " ".join(str(v) for v in ico.values())
    evidence = " ".join(cited_passages)

    return _verify_explicit_requirements(
        source, evidence, UNIT_PATTERNS
    )


def verify_temporal_match(ico, cited_passages):
    source = " ".join(str(v) for v in ico.values())
    evidence = " ".join(cited_passages)

    return _verify_explicit_requirements(
        source, evidence, TIME_PATTERNS
    )


def _has_direction_negation(text, start, end):
    """Check whether a nearby negation invalidates a directional claim."""
    window_start = max(0, start - 45)
    window_end = min(len(text), end + 45)
    context = text[window_start:window_end]

    return any(
        re.search(pattern, context, flags=re.IGNORECASE)
        for pattern in DIRECTION_NEGATION_PATTERNS
    )


def _has_supported_direction(patterns, text):
    """Find a directional significance claim not locally negated."""
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if not _has_direction_negation(
                text, match.start(), match.end()
            ):
                return True

    return False


def verify_decision_match(answer, cited_passages):
    """Check whether cited text contains a compatible significance claim.

    This is a conservative lexical consistency check, not a clinical
    semantic entailment model.
    """
    if not answer or not cited_passages:
        return None

    text = " ".join(cited_passages).lower()

    patterns = {
        "significantly increased": [
            r"\bsignificantly\s+(?:higher|greater|increased|improved)\b",
            r"\b(?:higher|greater|increased|improved)"
            r"\b.{0,60}\b(?:statistically significant|significant)\b",
        ],
        "significantly decreased": [
            r"\bsignificantly\s+(?:lower|less|decreased|reduced)\b",
            r"\b(?:lower|less|decreased|reduced)"
            r"\b.{0,60}\b(?:statistically significant|significant)\b",
        ],
        "no significant difference": [
            r"\bno significant difference\b",
            r"\bno statistically significant difference\b",
            r"\bnot statistically significant\b",
            r"\bdid not differ significantly\b",
            r"\bthere was no significant difference\b",
        ],
    }

    if answer not in patterns:
        return None

    if answer == "no significant difference":
        # A negated no-difference statement must not count as support.
        if re.search(
            r"\b(?:not|never)\s+(?:a\s+)?"
            r"no significant difference\b",
            text,
        ):
            return False

        return bool(any(
            re.search(pattern, text)
            for pattern in patterns[answer]
        ))

    return _has_supported_direction(patterns[answer], text)


def verify_ei_prediction(packet, prediction):
    evidence_text = prediction.get("evidence", "")
    cited_ids = extract_cited_passage_ids(evidence_text)

    passages_by_id = {
        passage["passage_id"]: passage["text"]
        for passage in packet.get("retrieval", {}).get("passages", [])
        if passage.get("passage_id") and passage.get("text")
    }

    cited_passages = [
        passages_by_id[f"P{number}"]
        for number in cited_ids
        if f"P{number}" in passages_by_id
    ]

    verification = {
        "entity_match": verify_entity_match(
            packet.get("ico", {}), cited_passages
        ),
        "unit_match": verify_unit_match(
            packet.get("ico", {}), cited_passages
        ),
        "temporal_match": verify_temporal_match(
            packet.get("ico", {}), cited_passages
        ),
        "decision_match": verify_decision_match(
            prediction.get("answer"), cited_passages
        ),
    }

    diagnostics = {
        "cited_passage_ids": [f"P{n}" for n in cited_ids],
        "resolved_cited_passage_ids": [
            f"P{n}" for n in cited_ids if f"P{n}" in passages_by_id
        ],
        "unresolved_cited_passage_ids": [
            f"P{n}" for n in cited_ids if f"P{n}" not in passages_by_id
        ],
        "cited_passage_count": len(cited_passages),
        "verification_method": "conservative_rule_based",
    }

    return verification, diagnostics

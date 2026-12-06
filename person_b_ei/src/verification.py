
import re


UNIT_RE = re.compile(
    r"(?<![a-z])(?:"
    r"%|percent|mmhg|mg\s*/\s*dl|mmol\s*/\s*l|"
    r"umol\s*/\s*l|µmol\s*/\s*l|kg\s*/\s*m2|"
    r"bmi|beats?\s*/\s*min|bpm|ml\s*/\s*min|"
    r"mg\s*/\s*kg|ng\s*/\s*ml|pg\s*/\s*ml|"
    r"nmol\s*/\s*ml|mg|g|kg|ml|mmol|umol|"
    r"nmol|hours?|days?|weeks?|months?|years?"
    r")(?![a-z])",
    re.IGNORECASE,
)

TIME_RE = re.compile(
    r"\b(?:"
    r"(?:at|after|before|within|over|for)\s+"
    r"\d+(?:\.\d+)?\s*(?:hours?|days?|weeks?|months?|years?)|"
    r"(?:week|month|day|year|hour)\s+\d+|"
    r"baseline|follow[- ]?up|post[- ]?treatment|"
    r"pre[- ]?treatment|long[- ]?term|short[- ]?term"
    r")\b",
    re.IGNORECASE,
)

NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|without|failed to|"
    r"did not|does not|do not|was not|were not|"
    r"non[- ]?significant|nonsignificant)\b",
    re.IGNORECASE,
)

DIRECTION_PATTERNS = {
    "significantly increased": [
        r"\bsignificantly\s+(?:higher|greater|increased|improved|"
        r"elevated|larger|more)\b",
        r"\b(?:higher|greater|increased|improved|elevated|larger|more)"
        r"\b.{0,100}\b(?:statistically significant|significant)\b",
        r"\b(?:significant|statistically significant)\b"
        r".{0,100}\b(?:increase|improvement|elevation|higher|greater)\b",
    ],
    "significantly decreased": [
        r"\bsignificantly\s+(?:lower|less|decreased|reduced|declined)\b",
        r"\b(?:lower|less|decreased|reduced|declined)"
        r"\b.{0,100}\b(?:statistically significant|significant)\b",
        r"\b(?:significant|statistically significant)\b"
        r".{0,100}\b(?:decrease|reduction|decline|lower)\b",
    ],
}

NO_DIFFERENCE_PATTERNS = [
    r"\bno\s+(?:statistically\s+)?significant\s+difference\b",
    r"\bnot\s+statistically\s+significant\b",
    r"\bdid\s+not\s+differ\s+significantly\b",
    r"\bno\s+significant\s+change\b",
    r"\bno\s+significant\s+effect\b",
    r"\bno\s+significant\s+between[- ]group\s+difference\b",
    r"\bthere\s+was\s+no\s+significant\s+difference\b",
    r"\bdid\s+not\s+reach\s+(?:statistical|clinical)\s+significance\b",
    r"\bfailed\s+to\s+reach\s+(?:statistical|clinical)\s+significance\b",
]


def _normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def extract_cited_passage_ids(evidence_text):
    return list(dict.fromkeys(
        re.findall(r"\bP(\d+)\b", str(evidence_text), re.IGNORECASE)
    ))


def _entity_variants(value):
    """Return conservative full-phrase, acronym and explicit aliases."""
    normalized = _normalize(value)
    if not normalized:
        return set()

    tokens = normalized.split()
    variants = {normalized}

    if len(tokens) >= 2:
        variants.add("".join(token[0] for token in tokens))

    aliases = {
        "sheehan disability scale": {"sds", "sds total score"},
        "total oxidant status": {"tos"},
        "total antioxidant status": {"tas"},
        "oxidative stress index": {"osi"},
        "laparoscopic appendectomy": {"la"},
        "open appendectomy": {"oa"},
        "butenafine": {"btf"},
        "bifonazole": {"bfz"},
        "placebo": {"control", "control group"},
        "control": {"control group"},
        "single injection palonosetron": {
            "single-injection group", "single injection group"
        },
        "continuous palonosetron infusion": {
            "continuous infusion group"
        },
        "aerobic exercise training sessions": {
            "aerobic exercise training", "training group"
        },
        "spermatozoa viability": {
            "sperm viability", "viability of spermatozoa"
        },
    }

    variants.update(aliases.get(normalized, set()))
    return {_normalize(item) for item in variants}


def _contains_phrase(text, phrase):
    return bool(re.search(
        r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])",
        text,
    ))


def verify_entity_match(ico, cited_passages):
    combined = _normalize(" ".join(cited_passages))
    required = [
        ico.get("outcome", ""),
        ico.get("intervention", ""),
        ico.get("comparator", ""),
    ]

    if not combined or not all(str(x).strip() for x in required):
        return None

    for value in required:
        variants = _entity_variants(value)
        if not any(_contains_phrase(combined, v) for v in variants):
            return False

    return True


def _unit_tokens(text):
    return {
        re.sub(r"\s+", "", match.group(0).lower())
        for match in UNIT_RE.finditer(str(text))
    }


def verify_unit_match(ico, cited_passages, question=""):
    source = " ".join(
        [str(question)] + [str(v) for v in ico.values()]
    )
    evidence = " ".join(cited_passages)

    required = _unit_tokens(source)
    if not required:
        return 1

    available = _unit_tokens(evidence)
    return int(required.issubset(available))


def _normalize_time(match):
    value = re.sub(r"\s+", " ", match.lower()).strip()
    value = re.sub(
        r"\b(?:at|after|before|within|over|for)\s+", "", value
    )
    value = re.sub(
        r"(\d+(?:\.\d+)?)\s*(hours?|days?|weeks?|months?|years?)",
        r"\1 \2",
        value,
    )
    value = re.sub(r"\bweek\s+(\d+)\b", r"\1 weeks", value)
    value = re.sub(r"\bmonth\s+(\d+)\b", r"\1 months", value)
    value = re.sub(r"\bday\s+(\d+)\b", r"\1 days", value)
    value = re.sub(r"\byear\s+(\d+)\b", r"\1 years", value)
    value = re.sub(r"\bhour\s+(\d+)\b", r"\1 hours", value)
    value = re.sub(r"\b(1)\s+hours\b", r"\1 hour", value)
    value = re.sub(r"\b(1)\s+days\b", r"\1 day", value)
    value = re.sub(r"\b(1)\s+weeks\b", r"\1 week", value)
    value = re.sub(r"\b(1)\s+months\b", r"\1 month", value)
    value = re.sub(r"\b(1)\s+years\b", r"\1 year", value)
    return value


def _time_tokens(text):
    return {
        _normalize_time(match.group(0))
        for match in TIME_RE.finditer(str(text))
    }


def verify_temporal_match(ico, cited_passages, question=""):
    source = " ".join(
        [str(question)] + [str(v) for v in ico.values()]
    )
    evidence = " ".join(cited_passages)

    required = _time_tokens(source)
    if not required:
        return 1

    available = _time_tokens(evidence)
    return int(required.issubset(available))


def _sentences(text):
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", str(text))
        if part.strip()
    ]


def _claim_is_negated(sentence, match):
    # Examine only the clause leading into the claim.
    prefix = sentence[max(0, match.start() - 65):match.start()]
    suffix = sentence[match.end():min(len(sentence), match.end() + 20)]

    if re.search(
        r"\b(?:but|however|although|whereas)\b",
        prefix,
        re.IGNORECASE,
    ):
        prefix = re.split(
            r"\b(?:but|however|although|whereas)\b",
            prefix,
            flags=re.IGNORECASE,
        )[-1]

    if re.search(
        r"\b(?:not|no|never|without|failed to|did not|"
        r"does not|was not|were not)\b",
        prefix,
        re.IGNORECASE,
    ):
        return True

    if re.search(
        r"\b(?:not observed|not found|not demonstrated|"
        r"not detected)\b",
        suffix,
        re.IGNORECASE,
    ):
        return True

    return False


def _has_claim(patterns, text):
    for sentence in _sentences(text):
        for pattern in patterns:
            for match in re.finditer(pattern, sentence, re.IGNORECASE):
                if not _claim_is_negated(sentence, match):
                    return True
    return False


def verify_decision_match(answer, cited_passages):
    """Conservative lexical check; not semantic clinical entailment."""
    if not answer or not cited_passages:
        return None

    answer = _normalize(answer)
    text = " ".join(cited_passages)

    if answer == "no significant difference":
        return _has_claim(NO_DIFFERENCE_PATTERNS, text)

    if answer in DIRECTION_PATTERNS:
        return _has_claim(DIRECTION_PATTERNS[answer], text)

    return None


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

    ico = packet.get("ico", {})
    question = packet.get("question", "")

    verification = {
        "entity_match": verify_entity_match(ico, cited_passages),
        "unit_match": verify_unit_match(ico, cited_passages, question),
        "temporal_match": verify_temporal_match(ico, cited_passages, question),
        "decision_match": verify_decision_match(
            prediction.get("answer"), cited_passages
        ),
        "nli_entailment": None,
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

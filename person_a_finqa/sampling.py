"""
Person A. Operation-type stratified sampling for the capped splits (locked doc 0.6:
"stratified by operation type for A").

Stratum = the SET of DSL operations in the gold program (e.g. {subtract, divide}). Allocation is
proportional with a small per-stratum floor so rare-but-important strata (table_*, exp, greater)
are guaranteed to appear instead of being rounded away. Deterministic for a given seed, so the
same 400 train examples are reproducible and cached LLM responses stay valid.

Use the SAME function for train / dev / test caps (each split sampled independently from its own
pool, with its own fixed seed recorded in configs/locked_config.yaml).
"""
import random
import re
from collections import defaultdict

_OP_RE = re.compile(r"([a-z_]+)\(")


def op_signature(program: str) -> tuple:
    """('divide', 'subtract') for 'subtract(1,2), divide(#0, 2)'."""
    return tuple(sorted(set(_OP_RE.findall(program or ""))))


def stratified_sample(examples, n, seed=13, floor=3):
    """
    examples: list of FinQA example dicts (need ex["qa"]["program"]).
    Returns (sample, report). `report` maps signature -> (pool_size, sampled) for the write-up.
    """
    if n >= len(examples):
        return list(examples), {"note": "n >= pool; returned everything"}

    strata = defaultdict(list)
    for idx, ex in enumerate(examples):
        strata[op_signature(ex["qa"]["program"])].append(idx)

    sizes = {k: len(v) for k, v in strata.items()}
    total = len(examples)

    # 1) floor for every stratum (capped by its size)
    alloc = {k: min(sizes[k], floor) for k in strata}
    # if floors alone exceed n, shrink the floor uniformly instead of failing
    while sum(alloc.values()) > n and floor > 1:
        floor -= 1
        alloc = {k: min(sizes[k], floor) for k in strata}
    # 2) distribute the rest proportionally to remaining capacity (largest-remainder)
    remaining = n - sum(alloc.values())
    if remaining > 0:
        cap = {k: sizes[k] - alloc[k] for k in strata}
        cap_total = sum(cap.values())
        raw = {k: remaining * cap[k] / cap_total for k in strata} if cap_total else {}
        base = {k: min(cap[k], int(raw[k])) for k in raw}
        for k in base:
            alloc[k] += base[k]
        left = n - sum(alloc.values())
        order = sorted(raw, key=lambda k: raw[k] - int(raw[k]), reverse=True)
        i = 0
        while left > 0 and order:
            k = order[i % len(order)]
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                left -= 1
            i += 1
            if i > 10 * len(order) + n:   # safety: cannot place more
                break

    rng = random.Random(seed)
    chosen = []
    for k in sorted(strata):
        chosen.extend(rng.sample(strata[k], alloc[k]))
    chosen.sort()
    report = {k: (sizes[k], alloc[k]) for k in sorted(strata)}
    return [examples[i] for i in chosen], report

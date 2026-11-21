import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from person_a_finqa.sampling import op_signature, stratified_sample


def _pool():
    spec = [("subtract(1, 2), divide(#0, 2)", 700), ("add(1, 2)", 200), ("multiply(1, 2)", 60),
            ("table_average(a, none)", 30), ("exp(1, 2)", 8), ("greater(1, 2)", 2)]
    pool = []
    for prog, count in spec:
        for i in range(count):
            pool.append({"id": f"{prog[:6]}-{i}", "qa": {"program": prog}})
    return pool


def test_signature_is_order_and_repeat_insensitive():
    assert op_signature("subtract(1, 2), divide(#0, 2)") == ("divide", "subtract")
    assert op_signature("divide(1, 2), subtract(#0, 2), divide(#1, 3)") == ("divide", "subtract")
    assert op_signature("") == ()


def test_exact_size_no_duplicates_and_deterministic():
    pool = _pool()
    a, _ = stratified_sample(pool, 100, seed=7)
    b, _ = stratified_sample(pool, 100, seed=7)
    assert len(a) == 100 and len({e["id"] for e in a}) == 100
    assert [e["id"] for e in a] == [e["id"] for e in b]
    c, _ = stratified_sample(pool, 100, seed=8)
    assert [e["id"] for e in a] != [e["id"] for e in c]          # seed actually matters


def test_rare_strata_are_guaranteed_present():
    _, report = stratified_sample(_pool(), 100, seed=1, floor=3)
    by_sig = {k: v for k, v in report.items()}
    assert by_sig[("greater",)][1] == 2                  # whole stratum (size 2) kept
    assert by_sig[("exp",)][1] >= 3                      # floor honoured
    assert by_sig[("table_average",)][1] >= 3


def test_big_stratum_still_gets_the_largest_share():
    _, report = stratified_sample(_pool(), 100, seed=1)
    sampled = {k: v[1] for k, v in report.items()}
    assert sampled[("divide", "subtract")] == max(sampled.values())


def test_n_larger_than_pool_returns_everything():
    pool = _pool()[:20]
    out, _ = stratified_sample(pool, 400)
    assert len(out) == 20

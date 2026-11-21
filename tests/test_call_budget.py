import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm import call_budget as cb


def _with_tmp_budget(fn):
    old = cb.BUDGET_FILE
    with tempfile.TemporaryDirectory() as d:
        cb.BUDGET_FILE = Path(d) / "budget.json"
        try:
            fn()
        finally:
            cb.BUDGET_FILE = old


def test_increments_and_persists():
    def body():
        cb.check_and_increment(1, "a")
        cb.check_and_increment(2, "b")
        assert cb._load()["calls"] == 3
        assert cb.remaining() == (cb.MONTHLY_CAP - cb.SAFETY_MARGIN) - 3
    _with_tmp_budget(body)


def test_refuses_to_cross_limit():
    def body():
        limit = cb.MONTHLY_CAP - cb.SAFETY_MARGIN
        cb.BUDGET_FILE.write_text(json.dumps({"month": cb._load()["month"], "calls": limit}))
        try:
            cb.check_and_increment(1, "over")
        except RuntimeError:
            pass
        else:
            raise AssertionError("budget guard did not raise at the limit")
        assert cb._load()["calls"] == limit      # refused call must not be counted
    _with_tmp_budget(body)


def test_new_month_resets():
    def body():
        cb.BUDGET_FILE.write_text(json.dumps({"month": "1999-01", "calls": 900}))
        assert cb._load()["calls"] == 0
    _with_tmp_budget(body)

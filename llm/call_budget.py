"""
Cohere trial key = 1,000 calls/MONTH, resets 1st of month, no daily recovery.
A debugging loop that forgets a `break` can burn the whole month's budget in
minutes. This tracks spend locally and refuses to make a call that would
cross the budget. Not a substitute for Cohere's own 429 — a tripwire that
fires BEFORE you hit it, with a message that tells you why.

File-based, not a database: this is a single-developer guard, not shared
project state. Each person using Cohere needs their own budget file / key.
"""
import json
from datetime import datetime
from pathlib import Path

BUDGET_FILE = Path(__file__).parent / ".cohere_call_budget.json"
MONTHLY_CAP = 1000
SAFETY_MARGIN = 50  # stop at CAP - MARGIN, not at the exact wall


def _load():
    if not BUDGET_FILE.exists():
        return {"month": datetime.now().strftime("%Y-%m"), "calls": 0}
    data = json.loads(BUDGET_FILE.read_text())
    current_month = datetime.now().strftime("%Y-%m")
    if data.get("month") != current_month:
        # new month, Cohere's cap reset too
        data = {"month": current_month, "calls": 0}
    return data


def _save(data):
    BUDGET_FILE.write_text(json.dumps(data))


def check_and_increment(n_calls: int = 1, label: str = ""):
    """
    Call this BEFORE making n_calls real Cohere requests. Raises if it would
    exceed the safety-margined budget. On success, records the spend —
    call this even for a single call, don't batch-report at the end (if
    your script crashes mid-run you want the real count, not zero).
    """
    data = _load()
    projected = data["calls"] + n_calls
    limit = MONTHLY_CAP - SAFETY_MARGIN
    if projected > limit:
        raise RuntimeError(
            f"Cohere call budget guard: {data['calls']} used this month, "
            f"+{n_calls} would hit {projected} (limit {limit}, hard cap "
            f"{MONTHLY_CAP}). Resets 1st of month. Label: {label!r}. "
            f"If this is a deliberate full run, raise SAFETY_MARGIN manually "
            f"after confirming the count — don't bypass this silently."
        )
    data["calls"] = projected
    _save(data)
    remaining = limit - projected
    print(f"[budget] +{n_calls} ({label}) -> {projected}/{limit} used, "
          f"{remaining} remaining this month")


def remaining() -> int:
    data = _load()
    return (MONTHLY_CAP - SAFETY_MARGIN) - data["calls"]


if __name__ == "__main__":
    print(f"Calls used this month: {_load()['calls']}")
    print(f"Remaining (with safety margin): {remaining()}")
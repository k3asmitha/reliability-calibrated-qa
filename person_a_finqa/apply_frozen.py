"""
Person A. Apply Person C's FROZEN FinQA calibrator + threshold to a finished run. No API calls, no refitting,
no threshold changes.

    python person_a_finqa/apply_frozen.py data/runs/cohere_test_n400_seed13_k15

Safety checks (the script aborts if any fails):
  1. SHA-256 of data/runs/frozen_finqa_calibrator.joblib equals the hash in frozen_finqa_calibration.json
  2. probabilities from the joblib model equal probabilities recomputed from the coefficients stored in the JSON
  3. applied to the DEV calibration csv it reproduces Person C's dev operating point (36 accepted, 7 errors)
Rule: accept an example when calibrated_probability >= threshold (same as calibration/selective_threshold.py).
Examples with no usable answer (incomplete / error) are ABSTENTIONS in the full-run denominator.

Writes  <prefix>.frozen_predictions.csv   one row per example in the run (the file to send to Person C)
        <prefix>.frozen_results.json      headline numbers at the frozen operating point
"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from person_a_finqa.pipeline import _read_sidecar  # noqa: E402

RUNS = ROOT / "data" / "runs"
META = RUNS / "frozen_finqa_calibration.json"
MODEL = RUNS / "frozen_finqa_calibrator.joblib"
DEV = RUNS / "cohere_dev_n400_seed13_k15"


def load_frozen():
    meta = json.loads(META.read_text(encoding="utf-8"))
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if sha != meta["model_sha256"]:
        sys.exit(f"ABORT: model hash {sha} != frozen hash {meta['model_sha256']} (wrong or modified artifact)")
    return meta, joblib.load(MODEL)


def probs_from_json(meta, X):
    """Independent re-computation from the stored scaler + logistic coefficients (no sklearn)."""
    z = (X - np.array(meta["scaler"]["mean"])) / np.array(meta["scaler"]["scale"])
    logit = z @ np.array(meta["logistic_regression"]["coefficient_for_class_1"]) \
        + meta["logistic_regression"]["intercept_for_class_1"]
    return 1.0 / (1.0 + np.exp(-logit))


def score(meta, model, df):
    names = meta["feature_names_in_order"]
    X = df[names].to_numpy(dtype=float)
    p = np.asarray(model.predict(df[names]), dtype=float)
    if not np.allclose(p, probs_from_json(meta, X), atol=1e-9):
        sys.exit("ABORT: joblib model and JSON coefficients disagree")
    return p


def operating_point(accepted, correct, total):
    n_acc = int(accepted.sum())
    errs = int((~correct[accepted]).sum()) if n_acc else 0
    return {"total_examples": int(total), "accepted": n_acc, "errors_among_accepted": errs,
            "risk": (errs / n_acc) if n_acc else None, "coverage": n_acc / total,
            "abstained": int(total - n_acc), "abstention_rate": 1 - n_acc / total}


def main():
    prefix = Path(sys.argv[1])
    meta, model = load_frozen()
    tau = meta["threshold_selection"]["threshold"]

    # 3. reproduce the dev operating point
    dev = pd.read_csv(f"{DEV}.calibration.csv")
    pd_dev = score(meta, model, dev)
    acc = pd_dev >= tau
    got = (int(acc.sum()), int((dev.is_correct.to_numpy()[acc] == 0).sum()))
    want = (meta["threshold_selection"]["accepted"], meta["threshold_selection"]["errors_among_accepted"])
    if got != want:
        sys.exit(f"ABORT: dev check failed: got accepted/errors {got}, Person C froze {want}")
    print(f"[check] sha256 OK; joblib == JSON coefficients; dev reproduces {want[0]} accepted / {want[1]} errors OK")

    # apply to the run
    calib = pd.read_csv(f"{prefix}.calibration.csv")
    if calib.empty:
        sys.exit("ABORT: no complete records in the calibration csv. Run finalize_run.py first.")
    calib["calibrated_probability"] = score(meta, model, calib)
    side = _read_sidecar(Path(f"{prefix}.sidecar.jsonl"))
    cal = calib.set_index("id")
    rows = []
    for i, r in side.items():
        if i in cal.index:
            p = float(cal.loc[i, "calibrated_probability"])
            rows.append({"id": i, "status": "scored", "is_correct": int(cal.loc[i, "is_correct"]),
                         "calibrated_probability": p, "accepted": int(p >= tau), "abstain_reason": ""})
        else:
            ic = r.get("is_correct")
            reason = ";".join(r.get("incomplete_reasons") or []) or r.get("error", "incomplete")[:60]
            rows.append({"id": i, "status": "no_usable_answer", "is_correct": "" if ic is None else int(bool(ic)),
                         "calibrated_probability": "", "accepted": 0, "abstain_reason": reason})
    out = pd.DataFrame(rows)
    out.to_csv(f"{prefix}.frozen_predictions.csv", index=False)

    total = len(out)
    acc = out.accepted.to_numpy() == 1
    correct = (pd.to_numeric(out.is_correct, errors="coerce").fillna(0).to_numpy() == 1)
    res = operating_point(acc, correct, total)
    res.update({"threshold": tau, "model_sha256": meta["model_sha256"], "complete_scored": int(len(calib)),
                "no_usable_answer": int(total - len(calib)),
                "accuracy_complete_only": float(calib.is_correct.mean()),
                "accuracy_all_examples": float(correct.sum() / total),
                "dev_reference": meta["threshold_selection"]})
    Path(f"{prefix}.frozen_results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "dev_reference"}, indent=2))
    print(f"\nwrote {prefix}.frozen_predictions.csv and {prefix}.frozen_results.json")


if __name__ == "__main__":
    main()

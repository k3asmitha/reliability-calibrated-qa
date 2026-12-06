import numpy as np
import pandas as pd
from person_a_finqa import apply_frozen as af


def test_operating_point_counts_abstentions_in_denominator():
    acc = np.array([True, True, False, False, False])
    correct = np.array([True, False, True, False, False])
    r = af.operating_point(acc, correct, 5)
    assert r["accepted"] == 2 and r["errors_among_accepted"] == 1 and r["risk"] == 0.5 and r["coverage"] == 0.4


def test_frozen_model_reproduces_person_c_dev_point():
    meta, model = af.load_frozen()
    dev = pd.read_csv(f"{af.DEV}.calibration.csv")
    p = af.score(meta, model, dev)
    acc = p >= meta["threshold_selection"]["threshold"]
    assert int(acc.sum()) == meta["threshold_selection"]["accepted"]
    assert int((dev.is_correct.to_numpy()[acc] == 0).sum()) == meta["threshold_selection"]["errors_among_accepted"]

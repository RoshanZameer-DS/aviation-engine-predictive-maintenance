import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import COLS, RUL_CAP, add_rul  # noqa: E402
from features import FeatureBuilder, rolling_slope  # noqa: E402
from policy import predictive, scheduled  # noqa: E402
from train import nasa_score  # noqa: E402


def toy_engines(seed=0, n_units=3, life=60):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, life + 1):
            r = {"unit": u, "cycle": c, "op1": 0.0, "op2": 0.0, "op3": 100.0}
            for i in range(1, 22):
                r[f"s{i}"] = 100.0 if i in (1, 5) else rng.normal(0, 1) + (c * 0.05 if i == 7 else 0)
            rows.append(r)
    return pd.DataFrame(rows, columns=COLS)


def test_rul_labels_count_down_to_zero_and_are_capped():
    df = add_rul(toy_engines(life=200))
    last = df[df.cycle == 200]
    assert (last["rul_raw"] == 0).all()
    assert df["rul"].max() == RUL_CAP
    assert df[df.unit == 1].set_index("cycle").loc[1, "rul_raw"] == 199


def test_nasa_score_is_zero_when_perfect_and_late_costs_more_than_early():
    assert nasa_score([10, 20], [10, 20]) == 0
    assert nasa_score([30], [20]) > nasa_score([10], [20])  # predicting too late is worse


def test_constant_sensors_are_dropped():
    fb = FeatureBuilder(1).fit(toy_engines())
    assert "s1" not in fb.sensors_ and "s5" not in fb.sensors_
    assert "s7" in fb.sensors_


def test_features_use_only_the_past():
    df = toy_engines()
    fb = FeatureBuilder(1).fit(df)
    before = fb.transform(df)
    edited = df.copy()
    edited.loc[(edited.unit == 1) & (edited.cycle > 40), "s7"] += 100  # change the FUTURE of engine 1
    after = fb.transform(edited)
    a = before[(before.unit == 1) & (before.cycle <= 40)].to_numpy()
    b = after[(after.unit == 1) & (after.cycle <= 40)].to_numpy()
    assert np.allclose(a, b)


def test_rolling_slope_of_a_straight_line_is_its_slope():
    x = (np.arange(40) * 2.0).reshape(-1, 1)
    assert np.allclose(rolling_slope(x, 15)[20:], 2.0)


def test_policy_costs():
    # one engine, life 100, perfect predictor: predicted RUL = true RUL
    pred = np.arange(99, -1, -1, dtype=float)
    eng = [(100, pred)]
    cost, fail = predictive(eng, threshold=0)  # pull when RUL hits 0 = flown 100 cycles, 0 life wasted
    assert fail == 0 and abs(cost - 1.0 / 100) < 1e-9
    cost_f, fail_f = scheduled(eng, interval=150)  # interval longer than life -> failure
    assert fail_f == 1 and abs(cost_f - 10.0 / 100) < 1e-9
    cost_s, _ = scheduled(eng, interval=50, life_cost=0.01)
    assert abs(cost_s - (1 + 0.01 * 50) / 50) < 1e-9

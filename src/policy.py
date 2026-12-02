"""Turn RUL predictions into a shop-visit decision and price it.

Renewal-reward logic: each engine is flown until it is pulled (planned) or fails (unplanned), then renewed.
Long-run cost per flown cycle = total cost / total cycles flown, so pulling too early is penalised twice
(wasted life, more visits) and so is flying to failure (big failure cost).

Costs (relative units, adjustable): planned visit = 1; failure = `fail_cost` visits; each cycle of
unused life thrown away = `life_cost`.
"""
import numpy as np
import pandas as pd


def engine_arrays(oof: pd.DataFrame, w: int = 3):
    """oof columns: unit, cycle, life, pred. Returns [(life, smoothed predicted-RUL array)] per engine.
    Smoothing is causal (mean of the last w predictions), so a single noisy reading cannot trigger a pull."""
    out = []
    for _, g in oof.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        out.append((int(g["life"].iloc[0]), smooth(g["pred"].to_numpy(), w)))
    return out


def smooth(p: np.ndarray, w: int = 3) -> np.ndarray:
    return pd.Series(p).rolling(w, min_periods=1).mean().to_numpy()


def predictive(engines, threshold: float, fail_cost=10.0, life_cost=0.005, planned_cost=1.0):
    """Pull the engine at the first cycle where the smoothed predicted RUL <= threshold."""
    cost = flown = 0.0
    fails = 0
    for life, pred in engines:
        hit = np.flatnonzero(pred <= threshold)
        if len(hit):
            t = hit[0] + 1  # cycles flown
            cost += planned_cost + life_cost * (life - t)
            flown += t
        else:
            cost += fail_cost
            flown += life
            fails += 1
    return cost / flown, fails / len(engines)


def scheduled(engines, interval: int, fail_cost=10.0, life_cost=0.005, planned_cost=1.0):
    """Status quo: pull every engine at a fixed age, whatever its condition."""
    cost = flown = 0.0
    fails = 0
    for life, _ in engines:
        if life > interval:
            cost += planned_cost + life_cost * (life - interval)
            flown += interval
        else:
            cost += fail_cost
            flown += life
            fails += 1
    return cost / flown, fails / len(engines)


def sweep(engines, kind: str, grid, **cost):
    f = predictive if kind == "predictive" else scheduled
    rows = [(g, *f(engines, g, **cost)) for g in grid]
    return pd.DataFrame(rows, columns=["setting", "cost_per_cycle", "failure_rate"])


THRESHOLDS = np.arange(0, 91, 3)
INTERVALS = np.arange(60, 361, 10)


def holdout_comparison(oof: pd.DataFrame, n_splits=30, seed=0, **cost):
    """Pick the best setting on half of the engines, price it on the OTHER half. Repeated random splits."""
    eng = engine_arrays(oof)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_splits):
        idx = rng.permutation(len(eng))
        half = len(eng) // 2
        tune, test = [eng[i] for i in idx[:half]], [eng[i] for i in idx[half:]]
        bp = sweep(tune, "predictive", THRESHOLDS, **cost).nsmallest(1, "cost_per_cycle")["setting"].iloc[0]
        bs = sweep(tune, "scheduled", INTERVALS, **cost).nsmallest(1, "cost_per_cycle")["setting"].iloc[0]
        cp, fp = predictive(test, bp, **cost)
        cs, fs = scheduled(test, bs, **cost)
        rows.append(dict(threshold=bp, interval=bs, predictive_cost=cp, scheduled_cost=cs, predictive_fail=fp, scheduled_fail=fs))
    r = pd.DataFrame(rows)
    r["saving"] = 1 - r["predictive_cost"] / r["scheduled_cost"]
    return r

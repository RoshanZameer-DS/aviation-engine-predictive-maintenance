"""Causal features: every value at cycle t uses only cycles <= t of the SAME engine.

Steps, all fitted on training engines only:
1. Operating regime (6 flight conditions in FD002/FD004) found with k-means on the 3 op settings.
2. Each sensor standardised within its regime, so a climb reading is not mistaken for degradation.
3. Constant sensors dropped.
4. Per engine and cycle: current value, 10-cycle exponential mean, 15-cycle slope, 10-cycle spread, plus age (cycle).
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.cluster import KMeans

from data import OPS, SENSORS

SLOPE_W, STD_W, EWM_SPAN = 15, 10, 10


def _windows(x: np.ndarray, w: int) -> np.ndarray:
    """(n, k) -> (n, k, w) trailing windows; the start is padded with the first row (no future data)."""
    pad = np.vstack([np.repeat(x[:1], w - 1, axis=0), x])
    return sliding_window_view(pad, w, axis=0)


def rolling_slope(x: np.ndarray, w: int = SLOPE_W) -> np.ndarray:
    t = np.arange(w) - (w - 1) / 2
    return (_windows(x, w) * t).sum(-1) / (t ** 2).sum()


def rolling_std(x: np.ndarray, w: int = STD_W) -> np.ndarray:
    return _windows(x, w).std(-1)


class FeatureBuilder:
    def __init__(self, n_regimes: int):
        self.n_regimes = n_regimes

    def _op_scale(self, a: np.ndarray) -> np.ndarray:
        return (a - self.op_mu_) / self.op_sd_

    def _regime(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_regimes == 1:
            return np.zeros(len(df), dtype=int)
        return self.km_.predict(self._op_scale(df[OPS].to_numpy()))

    def fit(self, train: pd.DataFrame):
        ops = train[OPS].to_numpy()
        self.op_mu_, self.op_sd_ = ops.mean(0), ops.std(0) + 1e-9
        if self.n_regimes > 1:
            self.km_ = KMeans(self.n_regimes, n_init=10, random_state=0).fit(self._op_scale(ops))
        reg = self._regime(train)
        self.mu_, self.sd_ = {}, {}
        for r in range(self.n_regimes):
            sub = train.loc[reg == r, SENSORS]
            self.mu_[r], self.sd_[r] = sub.mean(), sub.std().replace(0, np.nan)
        z = self._zscore(train, reg)
        self.sensors_ = [s for s in SENSORS if z[s].notna().all() and z[s].nunique() > 2]
        return self

    def _zscore(self, df: pd.DataFrame, reg: np.ndarray) -> pd.DataFrame:
        z = pd.DataFrame(index=df.index, columns=SENSORS, dtype=float)
        for r in range(self.n_regimes):
            m = reg == r
            z.loc[m] = (df.loc[m, SENSORS] - self.mu_[r]) / self.sd_[r]
        return z

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
        z = self._zscore(df, self._regime(df))[self.sensors_]
        out = []
        for _, g in z.groupby(df["unit"], sort=False):
            x = g.to_numpy()
            ewm = pd.DataFrame(x).ewm(span=EWM_SPAN, adjust=False).mean().to_numpy()
            block = np.hstack([x, ewm, rolling_slope(x), rolling_std(x)])
            out.append(pd.DataFrame(block, index=g.index))
        names = [f"{k}_{s}" for k in ("z", "ewm", "slope", "std") for s in self.sensors_]
        feats = pd.concat(out).sort_index()
        feats.columns = names
        feats["age"] = df["cycle"].to_numpy()
        feats.insert(0, "unit", df["unit"].to_numpy())
        feats.insert(1, "cycle", df["cycle"].to_numpy())
        return feats

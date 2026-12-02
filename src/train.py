"""Train, evaluate honestly, and write every artifact the app and dashboard need.

Run `python src/download_data.py` first. Output: models/, reports/metrics.json, artifacts/*.csv.gz
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import RUL_CAP, SUBSET_INFO, SUBSETS, add_rul, load_subset
from features import FeatureBuilder
from policy import holdout_comparison

ROOT = Path(__file__).resolve().parents[1]
REGIMES = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
BIN_EDGES = [15, 30, 50, 75, 100]


def nasa_score(pred, true):
    """NASA's asymmetric score: late predictions (pred > true) hurt more than early ones. Lower is better."""
    d = np.asarray(pred) - np.asarray(true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def metrics(pred, true):
    d = np.asarray(pred) - np.asarray(true)
    return {"rmse": float(np.sqrt(np.mean(d ** 2))), "mae": float(np.mean(np.abs(d))), "nasa_score": nasa_score(pred, true)}


def make_models():
    hgb = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    return {
        "Age-only baseline": ("age", HGB(max_iter=100, random_state=0)),
        "Ridge": ("all", make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
        "Gradient boosting": ("all", HGB(**hgb)),
    }


def last_rows(F: pd.DataFrame) -> pd.DataFrame:
    return F.loc[F.groupby("unit")["cycle"].idxmax()].set_index("unit")


def run(fd: str, out: dict):
    t0 = time.time()
    train, test, test_rul = load_subset(fd)
    train = add_rul(train).sort_values(["unit", "cycle"]).reset_index(drop=True)
    fb = FeatureBuilder(REGIMES[fd]).fit(train)
    Ftr, Fte = fb.transform(train), fb.transform(test)
    y, life = train["rul"].to_numpy(), train["life"].to_numpy()
    cols = [c for c in Ftr.columns if c not in ("unit", "cycle")]
    use = {"all": cols, "age": ["age"]}
    res = {"info": SUBSET_INFO[fd], "n_train_engines": int(train.unit.nunique()), "n_test_engines": int(test.unit.nunique()),
           "n_features": len(cols), "sensors_kept": fb.sensors_, "models": {}}
    last = last_rows(Fte)
    truth = test_rul.loc[last.index].to_numpy()
    for name, (fs, model) in make_models().items():
        model.fit(Ftr[use[fs]], y)
        p = np.clip(model.predict(last[use[fs]]), 0, RUL_CAP)
        res["models"][name] = {"test": metrics(p, truth)}
    # chosen model: gradient boosting
    gb = make_models()["Gradient boosting"][1].fit(Ftr[cols], y)
    joblib.dump({"features": cols, "builder": fb, "median": gb}, ROOT / "models" / f"{fd}.joblib", compress=3)
    # out-of-fold predictions on TRAIN engines (every cycle): used for the policy simulation and to calibrate the band
    oof = np.zeros(len(y))
    for tr_i, va_i in GroupKFold(5).split(Ftr, y, groups=Ftr["unit"]):
        m = make_models()["Gradient boosting"][1].fit(Ftr.iloc[tr_i][cols], y[tr_i])
        oof[va_i] = np.clip(m.predict(Ftr.iloc[va_i][cols]), 0, RUL_CAP)
    O = Ftr[["unit", "cycle"]].copy()
    O["life"], O["pred"], O["true_rul"], O["fd"] = life, oof, life - O["cycle"], fd
    res["oof_rmse_capped"] = float(np.sqrt(np.mean((oof - y) ** 2)))
    # 80% band = prediction + the 10th / 90th percentile of out-of-fold error, per prediction range
    resid = y - oof
    bins = np.digitize(oof, BIN_EDGES)
    band = {b: (np.quantile(resid[bins == b], 0.1), np.quantile(resid[bins == b], 0.9)) for b in np.unique(bins)}
    # predictions for every cycle of every test engine (used by the dashboards)
    P = Fte[["unit", "cycle"]].copy()
    P["pred"] = np.clip(gb.predict(Fte[cols]), 0, RUL_CAP)
    tb = np.digitize(P["pred"], BIN_EDGES)
    P["lo"] = np.clip(P["pred"] + np.array([band[b][0] if b in band else band[max(band)][0] for b in tb]), 0, RUL_CAP)
    P["hi"] = np.clip(P["pred"] + np.array([band[b][1] if b in band else band[max(band)][1] for b in tb]), 0, RUL_CAP)
    P["true_final_rul"] = P["unit"].map(test_rul)
    P["fd"] = fd
    # the 4 sensors that track wear best (|correlation| of the standardised value with RUL), kept for the dashboards
    corr = {c: abs(np.corrcoef(Ftr[c], y)[0, 1]) for c in cols if c.startswith("z_")}
    top = sorted(corr, key=corr.get, reverse=True)[:4]
    res["top_sensors"] = [t_[2:] for t_ in top]
    for rank, c in enumerate(top, 1):
        P[f"sensor{rank}"] = Fte[c].to_numpy()
        P[f"sensor{rank}_name"] = c[2:]
    L = P.loc[P.groupby("unit")["cycle"].idxmax()]
    res["models"]["Gradient boosting"]["interval_80_coverage"] = float(((L.true_final_rul >= L.lo) & (L.true_final_rul <= L.hi)).mean())
    need, alarm = L.true_final_rul <= 30, L.pred <= 30
    res["alarm_30"] = {"engines_needing_visit": int(need.sum()), "caught": int((need & alarm).sum()), "false_alarms": int((~need & alarm).sum())}
    h = holdout_comparison(O)
    res["policy_holdout"] = {"saving_mean": float(h.saving.mean()), "saving_sd": float(h.saving.std()), "saving_min": float(h.saving.min()),
                             "predictive_cost": float(h.predictive_cost.mean()), "scheduled_cost": float(h.scheduled_cost.mean()),
                             "predictive_fail": float(h.predictive_fail.mean()), "scheduled_fail": float(h.scheduled_fail.mean()),
                             "threshold_median": float(h.threshold.median()), "interval_median": float(h.interval.median())}
    # how much the saving depends on what a failure costs (planned visit = 1)
    res["policy_sensitivity"] = {str(fc): float(holdout_comparison(O, n_splits=10, fail_cost=float(fc)).saving.mean()) for fc in (2, 5, 10, 20, 50)}
    out[fd] = res
    print(f"{fd} done in {time.time() - t0:.0f}s", {k: round(v["test"]["rmse"], 1) for k, v in res["models"].items()}, flush=True)
    return P, O


if __name__ == "__main__":
    out, Ps, Os = {}, [], []
    for fd in SUBSETS:
        P, O = run(fd, out)
        Ps.append(P)
        Os.append(O)
    out["_meta"] = {"rul_cap": RUL_CAP, "cost_units": "planned visit = 1, failure = 10, unused cycle = 0.005"}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(out, indent=2))
    pd.concat(Ps).round(2).to_csv(ROOT / "artifacts" / "test_predictions.csv.gz", index=False)
    pd.concat(Os).round(2).to_csv(ROOT / "artifacts" / "oof_predictions.csv.gz", index=False)
    print("artifacts written")

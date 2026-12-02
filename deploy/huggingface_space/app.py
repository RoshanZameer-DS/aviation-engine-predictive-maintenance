"""Aviation Engine Maintenance Planner: from jet-engine sensor data to shop-visit decisions.

Reads the artifacts written by `python src/train.py`; no raw NASA data is needed to run it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent  # on a Space, app.py sits at the repo root next to artifacts/
ART = ROOT / "artifacts"
RED, AMBER, GREEN, BLUE, MUTED, PANEL = "#f43f5e", "#fbbf24", "#2dd4bf", "#60a5fa", "#8aa0bd", "#121c2f"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

st.set_page_config(page_title="Aviation Engine Maintenance Planner", page_icon="✈", layout="wide")
st.markdown(
    """<style>
    .block-container{padding-top:1.4rem;max-width:1300px}
    .kpi{background:#121c2f;border:1px solid #1f2d47;border-radius:14px;padding:14px 18px}
    .kpi .v{font-size:2rem;font-weight:700;line-height:1.1}
    .kpi .l{color:#8aa0bd;font-size:.78rem;letter-spacing:.08em;text-transform:uppercase}
    h1,h2,h3{letter-spacing:.01em}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def load():
    tp = pd.read_csv(ART / "test_predictions.csv.gz")
    oof = pd.read_csv(ART / "oof_predictions.csv.gz")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return tp, oof, metrics


def kpi(col, label, value, color="#e6edf7"):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v" style="color:{color}">{value}</div></div>', unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL, height=h,
                      margin=dict(l=10, r=10, t=40, b=10), font=dict(color="#e6edf7"), legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(gridcolor="#1f2d47")
    fig.update_yaxes(gridcolor="#1f2d47")
    return fig


def status(rul, red, amber):
    return np.where(rul <= red, "Pull now", np.where(rul <= amber, "Plan visit", "Healthy"))


def cost_curves(engines, thresholds, intervals, fail_cost, life_cost):
    """engines: list of (life, smoothed predicted-RUL array). Returns cost per flown cycle for both policies."""
    pred_cost, pred_fail = [], []
    for H in thresholds:
        cost = flown = fails = 0.0
        for life, sm in engines:
            hit = np.flatnonzero(sm <= H)
            if hit.size:
                t = hit[0] + 1
                cost += 1.0 + life_cost * (life - t)
                flown += t
            else:
                cost += fail_cost
                flown += life
                fails += 1
        pred_cost.append(cost / flown)
        pred_fail.append(fails / len(engines))
    sch_cost, sch_fail = [], []
    for N in intervals:
        cost = flown = fails = 0.0
        for life, _ in engines:
            if life > N:
                cost += 1.0 + life_cost * (life - N)
                flown += N
            else:
                cost += fail_cost
                flown += life
                fails += 1
        sch_cost.append(cost / flown)
        sch_fail.append(fails / len(engines))
    return np.array(pred_cost), np.array(pred_fail), np.array(sch_cost), np.array(sch_fail)


tp, oof, metrics = load()

st.title("✈ Aviation Engine Maintenance Planner")
st.caption("Aviation predictive maintenance: predicts how many flight cycles each turbofan jet engine has left, then turns that into a shop-visit decision. "
           "Data: NASA C-MAPSS simulated turbofan run-to-failure sets. Simulation, not real airline data.")

with st.sidebar:
    st.header("Fleet")
    fd = st.selectbox("Engine set", SUBSETS, format_func=lambda k: f"{k}: {metrics[k]['info']}")
    st.header("Alert levels (cycles left)")
    red = st.slider("Pull now at or below", 5, 60, 30)
    amber = st.slider("Plan a visit at or below", red + 5, 120, 60)
    st.header("Cost assumptions")
    fail_cost = st.slider("An in-service failure costs (planned visits)", 2, 50, 10)
    life_cost = st.slider("Cost per unused cycle thrown away", 0.0, 0.02, 0.005, 0.001)
    st.caption("Costs are relative: one planned shop visit = 1.")

T = tp[tp.fd == fd].copy()
last = T.loc[T.groupby("unit")["cycle"].idxmax()].copy()
last["status"] = status(last.pred, red, amber)
M = metrics[fd]
g = M["models"]["Gradient boosting"]

tab1, tab2, tab3, tab4 = st.tabs(["Fleet overview", "Engine detail", "Maintenance planner", "Model & method"])

with tab1:
    c = st.columns(5)
    kpi(c[0], "Engines in fleet", len(last))
    kpi(c[1], "Pull now", int((last.status == "Pull now").sum()), RED)
    kpi(c[2], "Plan a visit", int((last.status == "Plan visit").sum()), AMBER)
    kpi(c[3], "Healthy", int((last.status == "Healthy").sum()), GREEN)
    kpi(c[4], "Typical error", f"±{g['test']['mae']:.0f} cycles")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Fleet ranked by remaining life")
        tbl = last.sort_values("pred")[["unit", "cycle", "pred", "lo", "hi", "status"]].rename(
            columns={"unit": "Engine", "cycle": "Cycles flown", "pred": "Predicted cycles left", "lo": "Low (10%)", "hi": "High (90%)", "status": "Status"})
        tbl[["Predicted cycles left", "Low (10%)", "High (90%)"]] = tbl[["Predicted cycles left", "Low (10%)", "High (90%)"]].round(0).astype(int)
        st.dataframe(tbl, hide_index=True, height=380, use_container_width=True)
    with right:
        st.subheader("Prediction vs. actual (final cycle)")
        fig = go.Figure()
        for s, col in (("Pull now", RED), ("Plan visit", AMBER), ("Healthy", GREEN)):
            d = last[last.status == s]
            fig.add_trace(go.Scatter(x=d.true_final_rul, y=d.pred, mode="markers", name=s, marker=dict(color=col, size=8, opacity=.85),
                                     customdata=d.unit, hovertemplate="Engine %{customdata}<br>actual %{x:.0f}, predicted %{y:.0f}<extra></extra>"))
        m = float(max(last.true_final_rul.max(), last.pred.max()))
        fig.add_trace(go.Scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=MUTED, dash="dash"), name="perfect", hoverinfo="skip"))
        fig.update_xaxes(title="Actual cycles left")
        fig.update_yaxes(title="Predicted cycles left")
        st.plotly_chart(style(fig), use_container_width=True)
    st.caption(f"Predictions are capped at 125 cycles (a healthy engine's exact remaining life cannot be known). "
               f"The 10-90% band covers the true value for {g['interval_80_coverage']*100:.0f}% of engines (an ideal band covers 80%).")

with tab2:
    default = int(last.sort_values("pred").unit.iloc[0])
    unit = st.selectbox("Engine", sorted(last.unit.unique()), index=sorted(last.unit.unique()).index(default))
    E = T[T.unit == unit].sort_values("cycle")
    fe = E.iloc[-1]
    c = st.columns(4)
    kpi(c[0], "Cycles flown", int(fe.cycle))
    kpi(c[1], "Predicted cycles left", f"{fe.pred:.0f}", RED if fe.pred <= red else AMBER if fe.pred <= amber else GREEN)
    kpi(c[2], "Range (10-90%)", f"{fe.lo:.0f} to {fe.hi:.0f}")
    kpi(c[3], "Actual cycles left", int(fe.true_final_rul))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=E.cycle, y=E.hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=E.cycle, y=E.lo, fill="tonexty", fillcolor="rgba(96,165,250,.20)", line=dict(width=0), name="10-90% band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=E.cycle, y=E.pred, line=dict(color=BLUE, width=3), name="Predicted cycles left"))
    fig.add_trace(go.Scatter(x=[fe.cycle], y=[fe.true_final_rul], mode="markers", marker=dict(color=AMBER, size=13, symbol="diamond"), name="Actual at last cycle"))
    fig.add_hline(y=red, line=dict(color=RED, dash="dot"), annotation_text="pull now", annotation_font_color=RED)
    fig.add_hline(y=amber, line=dict(color=AMBER, dash="dot"), annotation_text="plan visit", annotation_font_color=AMBER)
    fig.update_xaxes(title="Flight cycle")
    fig.update_yaxes(title="Cycles left")
    first_alert = E[E.pred <= amber]
    st.subheader("Remaining-life forecast")
    st.plotly_chart(style(fig, 360), use_container_width=True)
    st.caption(f"The 'plan a visit' line was first crossed at cycle {int(first_alert.cycle.iloc[0])}." if len(first_alert) else "The 'plan a visit' line has not been crossed yet.")
    sens = go.Figure()
    for k in range(1, 5):
        name = E[f"sensor{k}_name"].iloc[0]
        sens.add_trace(go.Scatter(x=E.cycle, y=E[f"sensor{k}"], name=f"{name}", mode="lines"))
    sens.update_xaxes(title="Flight cycle")
    sens.update_yaxes(title="Standardised reading (0 = normal for its flight condition)")
    st.subheader("The four sensors that track wear best")
    st.plotly_chart(style(sens, 320), use_container_width=True)

with tab3:
    st.subheader("Predictive pulls vs. a fixed schedule")
    st.write("Same engines, two policies. **Scheduled**: pull every engine at a fixed age. **Predictive**: pull when the forecast says "
             "the remaining life has dropped below a threshold. Lower cost per flown cycle is better.")
    O = oof[oof.fd == fd]
    engines = []
    for _, e in O.sort_values(["unit", "cycle"]).groupby("unit"):
        engines.append((int(e.life.iloc[0]), pd.Series(e.pred.to_numpy()).rolling(3, min_periods=1).mean().to_numpy()))
    th, iv = np.arange(0, 91, 3), np.arange(60, 361, 10)
    pc, pf, sc, sf = cost_curves(engines, th, iv, fail_cost, life_cost)
    bp, bs = int(np.argmin(pc)), int(np.argmin(sc))
    c = st.columns(4)
    kpi(c[0], "Best predictive threshold", f"{th[bp]} cycles left")
    kpi(c[1], "Best fixed interval", f"{iv[bs]} cycles")
    kpi(c[2], "Saving (in-sample)", f"{(1 - pc[bp] / sc[bs]) * 100:.0f}%", GREEN)
    kpi(c[3], "In-service failures", f"{pf[bp]*100:.1f}% vs {sf[bs]*100:.1f}%")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=th, y=pc, mode="lines+markers", name="Predictive (x = pull when predicted cycles left is below)", line=dict(color=GREEN, width=3)))
    fig.add_hline(y=sc[bs], line=dict(color=AMBER, dash="dash"), annotation_text=f"best fixed schedule (every {iv[bs]} cycles)", annotation_position="top left", annotation_font_color=AMBER)
    fig.update_xaxes(title="Pull threshold (predicted cycles left)")
    fig.update_yaxes(title="Cost per flown cycle", range=[0, float(sc[bs]) * 2.4])
    st.plotly_chart(style(fig, 360), use_container_width=True)
    ph = M["policy_holdout"]
    st.info(f"**Honest check:** the numbers above choose the best setting on the same engines they price, so they flatter the result. "
            f"Choosing the setting on half the engines and pricing it on the other half (30 random splits, default costs) gives a saving of "
            f"**{ph['saving_mean']*100:.0f}% ± {ph['saving_sd']*100:.0f}%** (worst split {ph['saving_min']*100:.0f}%) for {fd}. "
            f"In-service failures: {ph['predictive_fail']*100:.0f}% predictive vs {ph['scheduled_fail']*100:.0f}% scheduled.")

with tab4:
    st.subheader("Accuracy on NASA's official test set")
    rows = []
    for k in SUBSETS:
        for name, v in metrics[k]["models"].items():
            rows.append({"Set": k, "Model": name, "RMSE (cycles)": round(v["test"]["rmse"], 1), "MAE": round(v["test"]["mae"], 1), "NASA score": round(v["test"]["nasa_score"])})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True, height=470)
    st.markdown(
        """**How it works**
1. **Flight conditions.** FD002 and FD004 mix 6 flight conditions; k-means finds them and every sensor is standardised *within* its condition, so a climb reading is not mistaken for wear.
2. **Features, past only.** Current value, 10-cycle exponential mean, 15-cycle slope and 10-cycle spread of every live sensor, plus engine age. Tests prove a feature never sees the future.
3. **Model.** Gradient boosting predicts remaining useful life (capped at 125 cycles). Two quantile models give a 10-90% band.
4. **Honest evaluation.** Scored on NASA's official test engines, which are cut off before failure and come with their true remaining life. Training engines are never used to score. Policy results use out-of-fold predictions grouped by engine, then split engines again into tune and test halves.
5. **Decision layer.** Predictions are turned into pull / plan / healthy flags and priced against a fixed-interval schedule.

**Limits.** The data is simulated, so real engines will be noisier. Costs are illustrative; set your own in the sidebar. The model sees only the sensors in the dataset.""")
    st.caption("Data: NASA Prognostics Center of Excellence, C-MAPSS (Saxena and Goebel, 2008), via a community mirror because NASA's server denied downloads on 2026-12-02.")

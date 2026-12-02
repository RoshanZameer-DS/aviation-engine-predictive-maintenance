"""Build docs/index.html: the "Fleet Control Tower", a standalone interactive dashboard (no server needed).

Reads artifacts/ and reports/metrics.json (written by train.py). Run: python src/build_dashboard.py
Open docs/index.html in a browser, or host the docs/ folder on GitHub Pages.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from policy import INTERVALS, THRESHOLDS, engine_arrays, predictive, scheduled

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
RED, AMBER, GREEN, BLUE, MUTED, PANEL, GRID = "#f43f5e", "#fbbf24", "#2dd4bf", "#60a5fa", "#8aa0bd", "#101a2e", "#1f2d47"
PULL, PLAN = 30, 60
CFG = {"displayModeBar": False, "responsive": True}


def base(fig, h):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      margin=dict(l=48, r=16, t=16, b=44), font=dict(color="#dbe6f5", size=12), legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def html(fig, div_id):
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CFG, div_id=div_id)


def engine_svg():
    """Front view of a turbofan drawn from maths: nacelle, 18 fan blades, hub."""
    cx = cy = 60
    blades = ""
    for i in range(18):
        a = 2 * math.pi * i / 18
        x1, y1 = cx + 14 * math.cos(a), cy + 14 * math.sin(a)
        x2, y2 = cx + 47 * math.cos(a + 0.35), cy + 47 * math.sin(a + 0.35)
        x3, y3 = cx + 47 * math.cos(a + 0.62), cy + 47 * math.sin(a + 0.62)
        x4, y4 = cx + 14 * math.cos(a + 0.28), cy + 14 * math.sin(a + 0.28)
        blades += f'<path d="M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f} L{x3:.1f},{y3:.1f} L{x4:.1f},{y4:.1f}Z" fill="#1c2c4a" stroke="#60a5fa" stroke-width=".6"/>'
    return (f'<svg viewBox="0 0 120 120" width="86" height="86"><circle cx="60" cy="60" r="56" fill="#0b1220" stroke="#fbbf24" stroke-width="2.4"/>'
            f'<circle cx="60" cy="60" r="51" fill="none" stroke="#2dd4bf" stroke-width=".8" stroke-dasharray="2 3"/>{blades}'
            f'<circle cx="60" cy="60" r="14" fill="#fbbf24"/><circle cx="60" cy="60" r="6" fill="#0b1220"/></svg>')


def build_subset(fd, tp, oof, metrics):
    M = metrics[fd]
    g = M["models"]["Gradient boosting"]
    T = tp[tp.fd == fd]
    last = T.loc[T.groupby("unit")["cycle"].idxmax()].copy()
    last["status"] = np.where(last.pred <= PULL, "Pull now", np.where(last.pred <= PLAN, "Plan visit", "Healthy"))
    cnt = last.status.value_counts()
    ph = M["policy_holdout"]
    kpis = [("Engines", len(last), "#e6edf7"), ("Pull now", int(cnt.get("Pull now", 0)), RED), ("Plan a visit", int(cnt.get("Plan visit", 0)), AMBER),
            ("Healthy", int(cnt.get("Healthy", 0)), GREEN), ("Typical error", f"±{g['test']['mae']:.0f} cyc", "#e6edf7"),
            ("Cost saved vs fixed schedule", f"{ph['saving_mean']*100:.0f}%", GREEN),
            ("In-service failures", f"{ph['predictive_fail']*100:.1f}% vs {ph['scheduled_fail']*100:.1f}%", "#e6edf7")]
    kpi_html = "".join(f'<div class="kpi"><div class="l">{l}</div><div class="v" style="color:{c}">{v}</div></div>' for l, v, c in kpis)

    donut = go.Figure(go.Pie(labels=["Pull now", "Plan a visit", "Healthy"], values=[cnt.get("Pull now", 0), cnt.get("Plan visit", 0), cnt.get("Healthy", 0)],
                             hole=.68, marker=dict(colors=[RED, AMBER, GREEN], line=dict(color="#0b1220", width=3)), textinfo="value", sort=False))
    donut.add_annotation(text=f"<b>{len(last)}</b><br>engines", showarrow=False, font=dict(size=18))
    base(donut, 280).update_layout(margin=dict(l=8, r=8, t=8, b=8), showlegend=True, legend=dict(orientation="h", y=-.05))

    risk = last.nsmallest(6, "pred")
    gauges = go.Figure()
    for i, (_, r) in enumerate(risk.iterrows()):
        gauges.add_trace(go.Indicator(mode="gauge+number", value=float(r.pred), number=dict(font=dict(size=26), suffix=""),
                                      title=dict(text=f"Engine {int(r.unit)}", font=dict(size=13, color=MUTED)),
                                      gauge=dict(axis=dict(range=[0, 125], tickwidth=0, tickcolor=GRID, nticks=6), bar=dict(color="#e6edf7", thickness=.28), bgcolor="rgba(0,0,0,0)", borderwidth=0,
                                                 steps=[dict(range=[0, PULL], color="rgba(244,63,94,.55)"), dict(range=[PULL, PLAN], color="rgba(251,191,36,.45)"), dict(range=[PLAN, 125], color="rgba(45,212,191,.30)")]),
                                      domain=dict(x=[(i % 3) / 3 + .01, (i % 3) / 3 + .31], y=[.60 if i < 3 else .02, .94 if i < 3 else .36])))
    base(gauges, 360).update_layout(margin=dict(l=8, r=8, t=24, b=8))

    sc = go.Figure()
    for s, col in (("Pull now", RED), ("Plan visit", AMBER), ("Healthy", GREEN)):
        d = last[last.status == s]
        sc.add_trace(go.Scatter(x=d.true_final_rul, y=d.pred, mode="markers", name=s, marker=dict(color=col, size=9, opacity=.85, line=dict(color="#0b1220", width=1)),
                                customdata=d.unit, hovertemplate="Engine %{customdata}<br>actual %{x:.0f} left<br>predicted %{y:.0f}<extra></extra>"))
    m = float(max(last.true_final_rul.max(), last.pred.max())) + 5
    sc.add_trace(go.Scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=MUTED, dash="dash", width=1), showlegend=False, hoverinfo="skip"))
    sc.update_xaxes(title="Actual cycles left")
    sc.update_yaxes(title="Predicted cycles left")
    base(sc, 330)

    # forecast strips for the 3 most at-risk engines
    fc = go.Figure()
    for k, (_, r) in enumerate(risk.head(3).iterrows()):
        E = T[T.unit == r.unit].sort_values("cycle").copy()
        for c_ in ("pred", "lo", "hi"):
            E[c_] = E[c_].rolling(5, min_periods=1).mean()
        col = [RED, AMBER, BLUE][k]
        fc.add_trace(go.Scatter(x=E.cycle, y=E.hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fc.add_trace(go.Scatter(x=E.cycle, y=E.lo, fill="tonexty", fillcolor=f"rgba({int(col[1:3],16)},{int(col[3:5],16)},{int(col[5:7],16)},.14)", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fc.add_trace(go.Scatter(x=E.cycle, y=E.pred, name=f"Engine {int(r.unit)}", line=dict(color=col, width=2.6)))
    fc.add_hline(y=PULL, line=dict(color=RED, dash="dot", width=1))
    fc.add_hline(y=PLAN, line=dict(color=AMBER, dash="dot", width=1))
    fc.update_xaxes(title="Flight cycle")
    fc.update_yaxes(title="Predicted cycles left")
    base(fc, 330)

    # cost curves at default costs, from out-of-fold predictions
    eng = engine_arrays(oof[oof.fd == fd])
    pc = [predictive(eng, h)[0] for h in THRESHOLDS]
    sc_ = [scheduled(eng, n)[0] for n in INTERVALS]
    best_s = min(sc_)
    cost = go.Figure()
    cost.add_trace(go.Scatter(x=THRESHOLDS, y=pc, mode="lines+markers", name="Predictive: pull when forecast falls below x", line=dict(color=GREEN, width=3)))
    cost.add_hline(y=best_s, line=dict(color=AMBER, dash="dash"), annotation_text="best fixed schedule", annotation_position="top left", annotation_font_color=AMBER)
    cost.update_xaxes(title="Pull threshold (predicted cycles left)")
    cost.update_yaxes(title="Cost per flown cycle", range=[0, best_s * 2.4])
    base(cost, 320)

    sens = M["policy_sensitivity"]
    sb = go.Figure(go.Bar(x=[f"{k}×" for k in sens], y=[v * 100 for v in sens.values()], marker=dict(color=BLUE), text=[f"{v*100:.0f}%" for v in sens.values()], textposition="outside"))
    sb.update_xaxes(title="What a failure costs, in planned shop visits")
    sb.update_yaxes(title="Saving vs fixed schedule (%)", range=[0, max(v * 100 for v in sens.values()) * 1.25])
    base(sb, 320)
    return dict(kpi=kpi_html, donut=html(donut, f"donut_{fd}"), gauges=html(gauges, f"gauge_{fd}"), scatter=html(sc, f"scatter_{fd}"),
                forecast=html(fc, f"fc_{fd}"), cost=html(cost, f"cost_{fd}"), sens=html(sb, f"sens_{fd}"), info=M["info"])


def build():
    tp = pd.read_csv(ROOT / "artifacts" / "test_predictions.csv.gz")
    oof = pd.read_csv(ROOT / "artifacts" / "oof_predictions.csv.gz")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    panes = {fd: build_subset(fd, tp, oof, metrics) for fd in SUBSETS}
    rows = [(k, n, metrics[k]["models"][n]["test"]["rmse"]) for k in SUBSETS for n in ("Age-only baseline", "Ridge", "Gradient boosting")]
    comp = go.Figure()
    for n, col in (("Age-only baseline", "#475569"), ("Ridge", BLUE), ("Gradient boosting", AMBER)):
        comp.add_trace(go.Bar(name=n, x=SUBSETS, y=[r[2] for r in rows if r[1] == n], marker=dict(color=col), text=[f"{r[2]:.0f}" for r in rows if r[1] == n], textposition="outside"))
    comp.update_layout(barmode="group")
    comp.update_yaxes(title="Error on NASA's test engines (RMSE, cycles) — lower is better")
    base(comp, 340)
    comp_html = html(comp, "compare")

    tabs = "".join(f'<button class="tab{" on" if i == 0 else ""}" data-fd="{fd}">{fd}</button>' for i, fd in enumerate(SUBSETS))
    pane_html = ""
    for i, fd in enumerate(SUBSETS):
        p = panes[fd]
        pane_html += f'''<section class="pane" id="pane_{fd}" style="display:{'block' if i == 0 else 'none'}">
  <p class="sub">{p['info']}</p>
  <div class="kpis">{p['kpi']}</div>
  <div class="grid">
    <div class="card c4"><h3>Fleet status</h3><p class="hint">Latest forecast for every engine in the test fleet</p>{p['donut']}</div>
    <div class="card c8"><h3>Most at-risk engines</h3><p class="hint">Predicted flight cycles left. Red: pull now (30 or fewer) · amber: plan a visit (60 or fewer)</p>{p['gauges']}</div>
    <div class="card c6"><h3>Remaining-life forecast</h3><p class="hint">Three most at-risk engines, smoothed over 5 cycles, with the 80% uncertainty band</p>{p['forecast']}</div>
    <div class="card c6"><h3>Forecast vs. reality</h3><p class="hint">Each dot is an engine at its last recorded cycle; on the dashed line the forecast is exact</p>{p['scatter']}</div>
    <div class="card c6"><h3>When to pull: predictive vs. fixed schedule</h3><p class="hint">Cost per flown cycle (planned visit = 1, failure = 10, wasted life = 0.005 per cycle). Lower is better</p>{p['cost']}</div>
    <div class="card c6"><h3>How much the saving depends on failure cost</h3><p class="hint">Setting chosen on half the engines, priced on the other half; average of 10 random splits</p>{p['sens']}</div>
  </div>
</section>'''

    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fleet Control Tower: Aviation Engine Predictive Maintenance</title>
<style>
:root{{--bg:#0b1220;--panel:#101a2e;--line:#1f2d47;--text:#e6edf7;--muted:#8aa0bd;--amber:#fbbf24;--teal:#2dd4bf;--red:#f43f5e}}
*{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(1200px 500px at 70% -10%,#16264a 0,#0b1220 60%);color:var(--text);font:14px/1.45 "Segoe UI",system-ui,sans-serif}}
header{{display:flex;align-items:center;gap:20px;padding:22px 32px 10px;border-bottom:1px solid var(--line)}}
header h1{{margin:0;font-size:1.65rem;letter-spacing:.14em;text-transform:uppercase;font-weight:700}}
.eyebrow{{color:var(--teal);font-size:.74rem;letter-spacing:.22em;text-transform:uppercase;font-weight:700;margin-bottom:2px}}
header h1 span{{color:var(--amber)}} header p{{margin:2px 0 0;color:var(--muted)}}
main{{max-width:1400px;margin:0 auto;padding:16px 28px 40px}}
.tabs{{display:flex;gap:8px;margin:6px 0 4px;flex-wrap:wrap}}
.tab{{background:var(--panel);color:var(--muted);border:1px solid var(--line);padding:9px 20px;border-radius:999px;font-weight:600;letter-spacing:.06em;cursor:pointer}}
.tab.on{{background:var(--amber);color:#0b1220;border-color:var(--amber)}}
.sub{{color:var(--muted);margin:10px 2px 14px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:14px}}
.kpi{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:13px 16px}}
.kpi .l{{color:var(--muted);font-size:.72rem;letter-spacing:.09em;text-transform:uppercase}} .kpi .v{{font-size:1.7rem;font-weight:700;line-height:1.15}}
.grid{{display:grid;grid-template-columns:repeat(12,1fr);gap:14px}} .c4{{grid-column:span 4}} .c6{{grid-column:span 6}} .c8{{grid-column:span 8}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:14px 16px 8px;min-width:0}}
.card h3{{margin:0;font-size:.95rem;letter-spacing:.05em;text-transform:uppercase}} .hint{{margin:2px 0 6px;color:var(--muted);font-size:.78rem}}
.wide{{margin-top:14px}} footer{{color:var(--muted);font-size:.78rem;padding:10px 32px 30px;max-width:1400px;margin:0 auto;border-top:1px solid var(--line)}}
@media(max-width:1000px){{.c4,.c6,.c8{{grid-column:span 12}}}}
</style></head><body>
<header>{engine_svg()}<div><div class="eyebrow">Aviation · Aircraft engine maintenance</div><h1>Fleet <span>Control Tower</span></h1><p>Predictive maintenance for turbofan jet engines: from sensor data to shop-visit decisions · NASA C-MAPSS simulated engines</p></div></header>
<main>
<div class="tabs">{tabs}</div>
{pane_html}
<div class="card wide"><h3>Accuracy: three models on NASA's official test engines</h3><p class="hint">Single-condition sets (FD001, FD003) are easier than the six-condition sets (FD002, FD004). The simple age-only baseline shows how much the sensors add</p>{comp_html}</div>
</main>
<footer>Data: NASA Prognostics Center of Excellence, C-MAPSS turbofan degradation simulation (Saxena and Goebel, 2008), loaded from a community mirror because NASA's server denied downloads on 2026-12-02. The engines are simulated, not real airline data; cost figures are illustrative relative units. Method, tests and code: see the repository README.</footer>
<script>{{
const tabs=document.querySelectorAll('.tab'),panes=document.querySelectorAll('.pane');
tabs.forEach(t=>t.onclick=()=>{{tabs.forEach(x=>x.classList.remove('on'));t.classList.add('on');
panes.forEach(p=>p.style.display=p.id==='pane_'+t.dataset.fd?'block':'none');
const pane=document.getElementById('pane_'+t.dataset.fd);
pane.querySelectorAll('.plotly-graph-div').forEach(d=>Plotly.Plots.resize(d));}});
}}</script></body></html>'''
    page = page.replace("<script>{", "<script>{", 1)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    page = page.replace("</head>", '<script src="plotly.min.js"></script></head>', 1)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print("wrote", DOCS / "index.html", f"{(DOCS / 'index.html').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    build()

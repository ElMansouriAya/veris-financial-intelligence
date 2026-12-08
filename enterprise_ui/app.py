"""VERIS — Enterprise dashboard (Dash).

Mise en page calée sur la maquette fournie : top bar + contrôles de
simulation, filtres, 7 cartes KPI, Revenue Forecast (éventail P05–P95 /
P25–P75 / médiane), Risk Intelligence, Monte Carlo Stress Testing,
bandeau VERIS Intelligence, et panneau « VERIS AI Analyst ».

Toute la logique de données est dans sim_bridge.py, la génération des
données en arrière-plan dans state.py. Ici : présentation + callbacks.

Lancer :  python -m enterprise_ui.app      puis   http://127.0.0.1:8050
Option :  VERIS_SIM_DAYS=365 python -m enterprise_ui.app   (démarrage plus court)
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback, ctx, dcc, html, no_update
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from enterprise_multiagent import MultiAgentConfig, VerisAgentState, VerisMultiAgentGraph
from enterprise_forecasting.store import MIN_MATURED_FOR_METRICS
from enterprise_forecasting.summary import model_forecast_summary
from enterprise_ui.model_fan import build_model_fan
from enterprise_ui.sim_bridge import dashboard_snapshot, memory_tick
from enterprise_ui.state import ENGINE, cache_path_for, normalize_base_revenue

_CFG = MultiAgentConfig()
_AGENT = VerisMultiAgentGraph(_CFG)

HORIZON_OPTIONS = [30, 60, 90, 180, 270]
RISK_ALERT_THRESHOLD = 0.60          # même seuil que compute_regime_label() dans sim_bridge.py
PLAY_INTERVAL_MS = int(os.environ.get("VERIS_PLAY_MS", "700"))   # ms par jour simulé (200 = 3,5x plus rapide)
RISK_WINDOW_DAYS = 90                # fenêtre (en jours) affichée par le graphe Risk Intelligence
UI_VERSION = "5.6"                   # affichée en bas de page : permet de vérifier QUEL code tourne

C = {
    "teal": "#2f5a49", "green": "#4f9d78", "orange": "#e9854f", "coral": "#e58a7a",
    "red": "#d9705f", "amber": "#d9a441", "muted": "#8b8f89", "grid": "#ebeae4",
    "sage": "#b7cfc0", "peach": "#f2c7a4",
}
FONT = dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=10.5, color=C["muted"])


# ── Formatage ──────────────────────────────────────────────────────────


def _money(v: Optional[float]) -> str:
    if v is None:
        return "—"
    v = float(v)
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1_000_000:
        return f"{sign}${a / 1_000_000:.1f}M"
    if a >= 1_000:
        return f"{sign}${a / 1_000:.1f}K"
    return f"{sign}${a:.0f}"


def _compact(n: float) -> str:
    n = float(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:.0f}"


def _pct(v: Optional[float], digits: int = 1) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def _delta(value: Optional[float], good_when: str) -> html.Div:
    """good_when = 'up' (une hausse est favorable) ou 'down' (une baisse est favorable)."""
    if value is None:
        return html.Div("—", className="v-kpi-delta flat")
    if abs(value) < 0.0005:
        return html.Div([html.I(className="bi bi-dash me-1"), "0.0%"], className="v-kpi-delta flat")
    up = value > 0
    good = (up and good_when == "up") or ((not up) and good_when == "down")
    cls = ("up" if up else "down") + ("-good" if good else "-bad")
    shown = min(abs(value), 9.99)
    return html.Div(
        [html.I(className=f"bi bi-arrow-{'up' if up else 'down'} me-1"), f"{'+' if up else '-'}{shown * 100:.1f}%"],
        className=f"v-kpi-delta {cls}",
    )


def _tone(score: float) -> str:
    if score >= RISK_ALERT_THRESHOLD:
        return "tone-bad"
    if score >= 0.35:
        return "tone-warn"
    return "tone-ok"


def _greeting() -> str:
    h = datetime.now().hour
    return "Good morning" if h < 12 else ("Good afternoon" if h < 18 else "Good evening")


def _now_hhmm() -> str:
    return datetime.now().strftime("%H:%M")


# ── Figures ────────────────────────────────────────────────────────────


def _base_layout(height: int, **extra: Any) -> Dict[str, Any]:
    layout = dict(
        height=height, margin=dict(l=44, r=14, t=6, b=34), font=FONT,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        hoverlabel=dict(font=dict(family=FONT["family"], size=11)),
    )
    layout.update(extra)
    return layout


def _axes(fig: go.Figure, x_title: Optional[str] = "Days", **x_extra: Any) -> None:
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, ticks="",
                     title=dict(text=x_title, font=dict(size=10.5), standoff=4) if x_title else None, **x_extra)
    fig.update_yaxes(gridcolor=C["grid"], gridwidth=1, zeroline=False, showline=False, ticks="")


def _blank_fig(height: int, message: Optional[str] = None) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(**_base_layout(height))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    if message:
        fig.add_annotation(text=message, showarrow=False, font=dict(size=12, color=C["muted"]), xref="paper", yref="paper", x=0.5, y=0.5)
    return fig


def _spark_fig(values: List[float]) -> go.Figure:
    fig = go.Figure()
    if len(values) > 1:
        fig.add_trace(go.Scatter(y=values, mode="lines", line=dict(color=C["green"], width=1.8, shape="spline", smoothing=0.6),
                                 fill="tozeroy", fillcolor="rgba(79,157,120,0.16)", hoverinfo="skip"))
    fig.update_layout(margin=dict(l=0, r=0, t=2, b=0), height=62, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, rangemode="tozero")
    return fig


def _forecast_fig(snap: Dict[str, Any], horizon: int, fan: Optional[Dict[str, Any]], view: str) -> go.Figure:
    """Courbe du modèle réel si disponible (`fan`, une prédiction par jour), sinon projection heuristique."""
    cumulative = view != "daily"
    dtick = 15 if horizon <= 90 else 30
    green_lo, green_hi = "rgba(79,157,120,0.13)", "rgba(79,157,120,0.27)"
    fig = go.Figure()

    if fan is not None and not cumulative:
        # Vue quotidienne : CA réel (passé) + prédiction du modèle de CHAQUE jour, passé (faite `horizon` jours
        # plus tôt) puis futur (les `horizon` prochains jours).
        px, fx = fan["past"]["x"], fan["x"]
        x = px + fx
        arr = {q: fan["past"]["daily"][q] + fan["daily"][q] for q in ("p05", "p25", "p50", "p75", "p95")}
        fig.add_trace(go.Scatter(x=x + x[::-1], y=arr["p95"] + arr["p05"][::-1], fill="toself", fillcolor=green_lo,
                                 line=dict(width=0), name="P05 – P95", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=arr["p75"] + arr["p25"][::-1], fill="toself", fillcolor=green_hi,
                                 line=dict(width=0), name="P25 – P75", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=px, y=fan["past"]["actual"], mode="lines", line=dict(color="#9a9d97", width=1.2),
                                 name="Actual revenue", hovertemplate="$%{y:,.0f}<extra>actual</extra>"))
        fig.add_trace(go.Scatter(x=x, y=arr["p50"], mode="lines", line=dict(color=C["teal"], width=2.0),
                                 name="Median (p50)", hovertemplate="$%{y:,.0f}<extra>model</extra>"))
        fig.add_vline(x=0, line_dash="dot", line_color="#b9bcb5", line_width=1.2, annotation_text="Today",
                      annotation_position="top", annotation_font=dict(size=10, color=C["muted"]))
        fig.update_layout(**_base_layout(232, margin=dict(l=52, r=16, t=14, b=62),
                                         legend=dict(orientation="h", x=0, y=-0.30, font=dict(size=10.5), itemsizing="constant")))
        _axes(fig, "Days (0 = today)", range=[min(px) if px else 0, fx[-1]], dtick=dtick)
        fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
        return fig

    if fan is None and not cumulative:
        # Keep the recent observed series visible while a model is unavailable;
        # the fallback remains clearly labeled as a seasonal heuristic.
        n = len(snap.get("forecast_p50") or [])
        if n == 0:
            return _blank_fig(232)
        history = list(snap.get("history_values") or [])[-90:]
        past_x = list(range(1 - len(history), 1))
        x = list(range(1, n + 1))
        lo, lq, med, uq, hi = (
            list(snap["forecast_" + k]) for k in ("p05", "p25", "p50", "p75", "p95")
        )
        fig.add_trace(go.Scatter(x=past_x, y=history, mode="lines",
                                 line=dict(color="#9a9d97", width=1.2), name="Actual revenue",
                                 hovertemplate="$%{y:,.0f}<extra>actual</extra>"))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], fill="toself", fillcolor="rgba(139,143,137,0.12)",
                                 line=dict(width=0), name="P05 – P95", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=uq + lq[::-1], fill="toself", fillcolor="rgba(139,143,137,0.22)",
                                 line=dict(width=0), name="P25 – P75", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=med, mode="lines",
                                 line=dict(color=C["green"], width=2.2, dash="dash"),
                                 name="Seasonal projection (heuristic)",
                                 hovertemplate="$%{y:,.0f}<extra>seasonal heuristic</extra>"))
        fig.add_trace(go.Scatter(x=[x[-1]], y=[med[-1]], mode="markers",
                                 marker=dict(color=C["green"], size=7), showlegend=False, hoverinfo="skip"))
        fig.add_vline(x=0, line_dash="dot", line_color="#b9bcb5", line_width=1.2, annotation_text="Today",
                      annotation_position="top", annotation_font=dict(size=10, color=C["muted"]))
        fig.add_annotation(text="HEURISTIC · weekly pattern + trend, not a trained model", xref="paper", yref="paper",
                           x=0.995, y=0.98, xanchor="right", yanchor="top", showarrow=False,
                           font=dict(size=10.5, color="#8b8f89"))
        fig.update_layout(**_base_layout(232, margin=dict(l=52, r=16, t=14, b=62),
                                         legend=dict(orientation="h", x=0, y=-0.30, font=dict(size=10.5),
                                                     itemsizing="constant")))
        _axes(fig, "Days (0 = today)", range=[past_x[0] if past_x else 0, x[-1]], dtick=dtick)
        fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
        return fig

    if fan is not None:                                   # vue cumulée construite sur les valeurs réelles de chaque jour
        x = fan["x"]
        lo, lq, med, uq, hi = (list(fan["cum"][k]) for k in ("p05", "p25", "p50", "p75", "p95"))
        x, lo, lq, med, uq, hi = [0] + x, [0.0] + lo, [0.0] + lq, [0.0] + med, [0.0] + uq, [0.0] + hi
    else:
        pre = "cum_" if cumulative else "forecast_"
        if not snap.get("cum_p50"):
            return _blank_fig(232)
        n = len(snap["cum_p50"])
        lo, lq, med, uq, hi = (list(snap[pre + k]) for k in ("p05", "p25", "p50", "p75", "p95"))
        x = list(range(1, n + 1))
        if cumulative:
            x, lo, lq, med, uq, hi = [0] + x, [0.0] + lo, [0.0] + lq, [0.0] + med, [0.0] + uq, [0.0] + hi

    heuristic = fan is None                # pas de modèle : projection heuristique, rendue VISIBLEMENT différente (pointillé)
    lo_fill, hi_fill = ("rgba(139,143,137,0.12)", "rgba(139,143,137,0.22)") if heuristic else (green_lo, green_hi)
    line_color = C["green"] if heuristic else C["teal"]
    fig.add_trace(go.Scatter(x=x + x[::-1], y=hi + lo[::-1], fill="toself", fillcolor=lo_fill,
                             line=dict(width=0), name="P05 – P95", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x + x[::-1], y=uq + lq[::-1], fill="toself", fillcolor=hi_fill,
                             line=dict(width=0), name="P25 – P75", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=med, mode="lines", line=dict(color=line_color, width=2.2, dash="dash" if heuristic else "solid"),
                             name="Seasonal projection (heuristic)" if heuristic else "Median (p50)",
                             hovertemplate="$%{y:,.0f}<extra>" + ("linear projection" if heuristic else "median") + "</extra>"))
    fig.add_trace(go.Scatter(x=[x[-1]], y=[med[-1]], mode="markers", marker=dict(color=line_color, size=7),
                             showlegend=False, hoverinfo="skip"))
    fig.update_layout(**_base_layout(232, margin=dict(l=52, r=16, t=6, b=62),
                                     legend=dict(orientation="h", x=0, y=-0.30, font=dict(size=10.5), itemsizing="constant")))
    if heuristic:
        fig.add_annotation(text="HEURISTIC · weekly pattern + trend, not a trained model", xref="paper", yref="paper",
                           x=0.995, y=0.98, xanchor="right", yanchor="top", showarrow=False,
                           font=dict(size=10.5, color="#8b8f89"))
    _axes(fig, "Days", range=[0, x[-1]], dtick=dtick)
    fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
    return fig


def _forecast_note(store: Any, fan: Optional[Dict[str, Any]], horizon: int, jour: int, cumulative: bool,
                   metrics: Optional[Dict[str, Any]], partial: Optional[Dict[str, Any]] = None) -> tuple:
    """(texte visible sur UNE ligne, détail complet en infobulle) : dit QUOI est affiché — modèle réel
    (famille, jour de ré-entraînement) ou projection simple — et pourquoi."""
    if fan is not None:
        n = (metrics or {}).get("n", 0)
        met = (f"metrics on {n} past days" if n >= MIN_MATURED_FOR_METRICS
               else f"metrics after {MIN_MATURED_FOR_METRICS} matured days ({n}/{MIN_MATURED_FOR_METRICS})")
        visible = (f"Model forecast · {fan['family']} · one prediction per day, made {horizon} d ahead · "
                   f"retrained day {fan['as_of_day'] + 1} · {met}")
        detail = (f"Model forecast: {fan['family']} passed the quality gate (MASE < 0.8, 90% coverage in [0.88, 0.92]). "
                  f"Each day, the +{horizon} d model predicts the revenue of the day {horizon} days later. Plotted side by side, "
                  f"these predictions give one value per day: the past ones are comparable to the actual revenue, and the next "
                  f"{horizon} days come from the {horizon} most recent daily predictions. The model was last retrained on day "
                  f"{fan['as_of_day'] + 1} using only data known that day.")
        if cumulative:
            visible += " · cumulative band = assumption"
            detail += (" Cumulative view: the median is the sum of the daily medians; its band assumes independent daily noise "
                       "and a persistent level error (this assumption is not validated).")
        return visible, detail
    base = "Seasonal heuristic projection"
    expl = " (weekly seasonal pattern + trend + residuals, not a trained model). The MASE / coverage shown are backtested on this heuristic, not on a model."
    if partial is not None:
        return (f"{base} · +{horizon} d model covers {partial['covered']}/{horizon} of the next days, full window from day {partial['first_full_day'] + 2}",
                f"{base}{expl} The model predicts one day per origin: the next {horizon} days need {horizon} consecutive daily predictions.")
    if store is None:
        return base + " · MASE / coverage backtested on this heuristic", base + expl
    st = store.status()
    h = st["horizons"].get(horizon)
    if st.get("error"):
        return f"{base} · forecast engine error", f"{base}{expl} Forecast engine error: {st['error']}"
    if h is None or h["state"] == "pending":
        return f"{base} · model forecasts queued…", base + expl
    if h["state"] == "selecting":
        done = sum(1 for v in st["horizons"].values() if v["state"] not in ("pending", "selecting"))
        return (f"{base} · selecting the best model for +{horizon} d ({done}/{len(st['horizons'])} horizons done)…",
                f"{base}{expl} The quality gate compares LightGBM, XGBoost and GradientBoosting by cross-validation; this runs once and is cached on disk.")
    if h["state"] == "gate_failed":
        return (f"{base} · no model passes the quality gate for +{horizon} d, so none is served",
                f"{base}{expl} The best candidate did not meet MASE < 0.8 and 90% coverage in [0.88, 0.92] on the selection window "
                f"(MASE {h.get('mase') and round(h['mase'], 3)}, coverage {h.get('coverage') and round(h['coverage'], 3)}).")
    if h["state"] == "insufficient":
        return f"{base} · not enough history for a +{horizon} d model", base + expl
    first = h.get("first_day")
    if first is not None and jour < first:
        return (f"{base} · {h['family']} passed the gate · model forecasts start at day {first + 1}",
                f"{base}{expl} The models need about 90 days of indicator history plus the training rows for this horizon.")
    return f"{base} · {h['family']} passed the gate · computing the next model forecast…", base + expl


def _forecast_badge(store: Any, fan: Optional[Dict[str, Any]], partial: Optional[Dict[str, Any]], horizon: int, jour: int) -> tuple:
    """Badge bien visible : l'écran montre-t-il un MODÈLE entraîné ou la projection simple ? Et sinon, pourquoi."""
    if fan is not None:
        return f"MODEL · {fan['family']}", "v-badge model", "Trained model, one prediction per day. Hover the note under the chart for details."
    if partial is not None:
        return (f"MODEL loading · {partial['covered']}/{horizon} d", "v-badge warm",
                "The model has predicted part of the next days; the full window is not ready yet.")
    if store is None:
        return "HEURISTIC", "v-badge off", "Weekly seasonal pattern plus trend, not a trained model."
    st = store.status()
    h = st["horizons"].get(horizon) or {}
    state = h.get("state")
    if st.get("error"):
        return "HEURISTIC · engine error", "v-badge off", st["error"]
    if state in (None, "pending", "selecting"):
        done = sum(1 for v in st["horizons"].values() if v["state"] not in ("pending", "selecting"))
        sel, el, avg, rem = st.get("selecting"), st.get("selecting_elapsed"), st.get("avg_selection_seconds"), st.get("remaining_horizons")
        text = "HEURISTIC · selecting models " + (f"+{sel} d · {_fmt_dur(el)} " if sel and el else "") + f"({done}/{len(st['horizons'])} done)"
        tip = ("The best model per horizon is being chosen with the quality gate. This runs once (several minutes on a laptop) "
               "and is cached on disk. Faster: run python -m enterprise_ui.warmup before opening the dashboard.")
        if avg and rem:
            tip += f" Estimated time left: about {_fmt_dur(max(avg * rem - (el or 0), 0))} (from the {len(st['horizons']) - rem} horizon(s) already done on this machine)."
        return text, "v-badge wait", tip
    if state == "gate_failed":
        return "HEURISTIC · no model passes the gate", "v-badge off", "No model met the quality gate for this horizon, so none is served."
    if state == "insufficient":
        return "HEURISTIC · not enough history", "v-badge off", "Not enough data to train a model for this horizon."
    first = h.get("first_day")
    if first is not None and jour < first:
        return (f"HEURISTIC · model starts day {first + 1}", "v-badge wait",
                "Models need ~90 days of indicators plus training rows. Use 'Jump to…' in the top bar to go further.")
    return "HEURISTIC · computing model…", "v-badge wait", "The model forecast for the current day is being computed in the background."


def _fmt_dur(seconds: Optional[float]) -> str:
    s = int(seconds or 0)
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def _version_stamp() -> str:
    path = cache_path_for(ENGINE.company, ENGINE.scenario, ENGINE.days, ENGINE.base_revenue)
    return f"VERIS UI v{UI_VERSION} · per-day model forecasts · cache: {path.name if path.exists() else 'none yet'}"


def _risk_fig(snap: Dict[str, Any]) -> go.Figure:
    scores = snap.get("risk_scores") or []
    if len(scores) < 2:
        return _blank_fig(140)
    n = min(RISK_WINDOW_DAYS, len(scores))
    ys = scores[-n:]
    last_day = int(snap.get("day_index", len(scores)))
    xs = list(range(last_day - n + 2, last_day + 2))      # numéros de jour 1-indexés, comme « Day N / total »
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C["orange"], width=1.8), fill="tozeroy",
                             fillcolor="rgba(233,133,79,0.12)", hovertemplate="%{y:.2f}<extra>risk</extra>"))
    fig.add_trace(go.Scatter(x=[xs[-1]], y=[ys[-1]], mode="markers", marker=dict(color=C["orange"], size=7),
                             showlegend=False, hoverinfo="skip"))
    fig.add_hline(y=RISK_ALERT_THRESHOLD, line_dash="dash", line_color=C["coral"], line_width=1.3,
                  annotation_text=f"Alert threshold {RISK_ALERT_THRESHOLD:.2f}", annotation_position="top left",
                  annotation_font=dict(size=10, color=C["coral"]))
    fig.update_layout(**_base_layout(140, margin=dict(l=36, r=14, t=4, b=34), showlegend=False))
    _axes(fig, "Days")
    fig.update_yaxes(range=[0, 1.02], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], tickformat=".1f")
    return fig


def _mc_fig(deltas: Optional[Dict[str, float]]) -> go.Figure:
    if not deltas:
        return _blank_fig(128, "Needs ~45 days of history")
    order = ["base", "stress", "choc", "optimiste"]
    names = {"base": "Base", "stress": "Stress", "choc": "Shock", "optimiste": "Optimistic"}
    colors = {"base": C["sage"], "stress": C["peach"], "choc": C["coral"], "optimiste": C["teal"]}
    ys = [float(deltas.get(k, 0.0)) * 100 for k in order]
    bar_kwargs = dict(
        x=[names[k] for k in order], y=ys, text=[f"{v:+.1f}%" for v in ys], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color="#4a524e"), width=0.5, hoverinfo="skip",
    )
    try:   # coins arrondis : Plotly >= 5.24 seulement
        fig = go.Figure(go.Bar(marker=dict(color=[colors[k] for k in order], cornerradius=6), **bar_kwargs))
    except ValueError:
        fig = go.Figure(go.Bar(marker=dict(color=[colors[k] for k in order]), **bar_kwargs))
    lo, hi = min(0.0, min(ys)), max(0.0, max(ys))
    pad = max((hi - lo) * 0.22, 6.0)
    fig.update_layout(**_base_layout(128, margin=dict(l=10, r=10, t=22, b=24), showlegend=False, hovermode=False))
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, ticks="", tickfont=dict(size=10.5))
    fig.update_yaxes(visible=False, range=[lo - (pad if lo < 0 else 0), hi + pad])
    fig.add_hline(y=0, line_color="#dcdbd5", line_width=1)
    return fig


# ── Chat ────────────────────────────────────────────────────────────────

WELCOME = ("Hello! I'm your financial copilot. Ask me about the **current regime**, the **risk score**, "
           "or the **forecast** of the simulation running on the left.")


def _serialize(messages: List[BaseMessage], previous: List[Dict[str, str]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            continue
        keep_time = previous[len(out)]["time"] if len(out) < len(previous) and previous[len(out)]["role"] == role else _now_hhmm()
        out.append({"role": role, "content": str(msg.content), "time": keep_time})
    return out


def _deserialize(stored: Optional[List[Dict[str, str]]]) -> List[BaseMessage]:
    msgs: List[BaseMessage] = []
    for item in stored or []:
        msgs.append(HumanMessage(content=item["content"]) if item.get("role") == "user" else AIMessage(content=item["content"]))
    return msgs


def _bubbles(stored: Optional[List[Dict[str, str]]]) -> html.Div:
    rows = []
    for m in stored or []:
        t = html.Span(m.get("time", ""), className="v-time")
        if m.get("role") == "user":
            rows.append(html.Div([html.Div([html.Div(m["content"]), t], className="v-bubble v-bubble-user"),
                                  html.Div("A", className="v-avatar")], className="v-msg v-msg-user"))
        else:
            note = [html.Div("⚠ " + m["note"], className="v-chat-note")] if m.get("note") else []
            rows.append(html.Div([html.Div(html.Img(src="/assets/star-teal.svg"), className="v-avatar v-avatar-ai"),
                                  html.Div([dcc.Markdown(m["content"])] + note + [t], className="v-bubble v-bubble-ai")],
                                 className="v-msg v-msg-ai"))
    return html.Div(rows, className="v-chat-flow")


_DOT = lambda: html.Span(className="v-dot")  # noqa: E731


def _llm_initial() -> tuple:
    """État de Groq AVANT toute question : une clé présente ne prouve pas que Groq répond."""
    if os.environ.get("GROQ_API_KEY"):
        return ("Groq · not tested yet", "v-chat-online wait",
                "A key was found, but Groq has not answered yet. The first chat answer shows whether it works. "
                "Full diagnostic: python -m enterprise_ui.check_llm")
    return ("Local mode · no key", "v-chat-online off",
            "No GROQ_API_KEY found: answers come from the local summary. Full diagnostic: python -m enterprise_ui.check_llm")


def _llm_online() -> bool:
    return bool(os.environ.get("GROQ_API_KEY"))


# ── Layout ──────────────────────────────────────────────────────────────


def _kpi(icon: str, label: str, key: str, sub: str) -> html.Div:
    return html.Div([
        html.Div([html.Span(html.I(className=f"bi {icon}"), className="v-ico"), html.Span(label)], className="v-kpi-head"),
        html.Div("—", id=f"kpi-{key}", className="v-kpi-value"),
        html.Div(id=f"kpi-{key}-delta"),
        html.Div(sub, id=f"kpi-{key}-sub", className="v-kpi-sub"),
    ], className="v-card v-kpi")


def _select(sel_id: str, options: List[Dict[str, Any]], value: Any) -> dbc.Select:
    return dbc.Select(id=sel_id, options=options, value=value, class_name="v-select")


def serve_layout() -> html.Div:
    info = ENGINE.info()
    chat0 = [{"role": "assistant", "content": WELCOME, "time": _now_hhmm()}]
    return html.Div([
        dcc.Store(id="sim-store", data={"jour_courant": ENGINE.jour, "playing": ENGINE.playing, "tick_result": None,
                                        "gen_id": info["gen_id"]}),
        dcc.Store(id="engine-info", data=info),
        dcc.Store(id="chat-store", data=chat0),
        dcc.Interval(id="play-interval", interval=PLAY_INTERVAL_MS, disabled=not ENGINE.playing),
        dcc.Interval(id="boot-poll", interval=700, disabled=(info["status"] != "loading")),
        # Rafraîchissement lent : quand la simulation est en pause, les prévisions calculées en arrière-plan
        # apparaissent sans que l'utilisateur ait à toucher quoi que ce soit.
        dcc.Interval(id="idle-refresh", interval=4000),

        # ── Top bar ──
        html.Div([
            html.Div([html.Img(src="/assets/star-dark.svg"), html.Span("VERIS", className="v-brand-name"),
                      html.Span("Financial Intelligence", className="v-brand-sub")], className="v-brand"),
            html.Div([
                html.Div([html.Span(className="v-dot", id="status-dot"), html.Span("Starting…", id="status-text")], className="v-pill"),
                html.Span("—", id="day-display", className="v-day"),
                html.Div(_select("jump-day", [{"label": "Jump to…", "value": "0"}] +      # valeur « 0 » (et non vide) : un sélecteur à valeur vide s'affiche blanc
                                 [{"label": f"Day {d}", "value": str(d)} for d in (100, 250, 300, 400, 500, 700, 1000, 1400)], "0"),
                         className="v-jump", title="Skip ahead without waiting for the simulation to play"),
                html.Button(html.I(className="bi bi-play-fill"), id="btn-play", className="v-circle-btn", title="Play"),
                html.Button(html.I(className="bi bi-pause-fill"), id="btn-pause", className="v-circle-btn", title="Pause"),
                html.Button(html.I(className="bi bi-arrow-clockwise"), id="btn-reset", className="v-circle-btn", title="Restart"),
            ], className="v-center"),
            html.Div(),
        ], className="v-topbar"),

        html.Div([
            # ── Colonne gauche ──
            html.Div([
                html.Div([
                    html.Div([
                        html.Div([html.I(), html.I(), html.I()], className="v-burger"),
                        html.Div([html.H1(_greeting()),
                                  html.P("Here's what's happening with your financial simulation.")]),
                    ], className="v-greet"),
                    html.Div([
                        html.Div([html.Label("Company type"), _select("filter-company", [
                            {"label": "Retail", "value": "retail"}, {"label": "SaaS / Technology", "value": "saas"},
                            {"label": "Services", "value": "services"}, {"label": "Industrie", "value": "industrie"}],
                            info["company"])], className="v-field"),
                        html.Div([html.Label("Scenario"), _select("filter-scenario", [
                            {"label": "Pessimistic", "value": "pessimiste"}, {"label": "Realistic", "value": "realiste"},
                            {"label": "Optimistic", "value": "optimiste"}], info["scenario"])], className="v-field"),
                        html.Div([
                            html.Label("Base revenue / month"),
                            html.Div([
                                html.Span(f"${info['base_revenue']:,.0f}", id="base-revenue-display", className="v-base-value"),
                                dcc.Input(id="base-revenue-input", type="number", value=info["base_revenue"],
                                          min=1, step=1, debounce=True, className="v-base-input",
                                          style={"display": "none"}),
                                html.Button(html.I(className="bi bi-pencil"), id="btn-edit-base-revenue",
                                            className="v-base-action", title="Edit base monthly revenue",
                                            **{"aria-label": "Edit base monthly revenue"}),
                                html.Button(html.I(className="bi bi-check-lg"), id="btn-apply-base-revenue",
                                            className="v-base-action", title="Apply and regenerate",
                                            style={"display": "none"}, **{"aria-label": "Apply base monthly revenue"}),
                                html.Button(html.I(className="bi bi-x-lg"), id="btn-cancel-base-revenue",
                                            className="v-base-action", title="Cancel",
                                            style={"display": "none"}, **{"aria-label": "Cancel base monthly revenue"}),
                            ], className="v-base-editor"),
                            html.Div("", id="base-revenue-error", className="v-base-error"),
                        ], className="v-field v-base-field"),
                    ], className="v-filters"),
                ], className="v-greet-row"),

                html.Div([html.Div(className="v-spinner"), html.Span("Generating simulation data…", id="banner-text")],
                         id="banner", className="v-banner"),

                # ── KPIs ──
                html.Div([
                    html.Div([
                        html.Div([html.Span([html.Span(className="v-dot on", id="regime-dot"), "Current Regime"]),
                                  html.I(className="bi bi-chevron-right")], className="v-regime-head"),
                        html.Div("—", id="kpi-regime", className="v-regime-value"),
                        html.Div(id="kpi-pstress", className="v-regime-sub"),
                        dcc.Graph(id="spark-stress", config={"displayModeBar": False, "staticPlot": True}, className="v-spark",
                                  figure=_spark_fig([])),
                    ], className="v-card v-regime"),
                    _kpi("bi-bar-chart-line", "Cumulative Revenue", "cumulative", "vs. previous 30d"),
                    _kpi("bi-graph-up", "Daily Revenue", "daily", "vs. previous day"),
                    _kpi("bi-people", "Orders / Clients", "orders", ""),
                    _kpi("bi-shield-check", "VaR 95%", "var", "vs. 30d earlier"),
                    _kpi("bi-graph-down-arrow", "ES 95%", "es", "vs. 30d earlier"),
                    _kpi("bi-activity", "Max Drawdown", "dd", "last 90 days"),
                ], className="v-kpis"),

                # ── Revenue Forecast ──
                html.Div([
                    html.Div([
                        html.Div([html.Span(html.I(className="bi bi-graph-up-arrow"), className="v-ico big"),
                                  html.Div([html.Div([html.H3("Revenue Forecast"),
                                                      html.Span("HEURISTIC", id="forecast-badge", className="v-badge off", title="")],
                                                     className="v-title-row"),
                                            html.P("Daily revenue forecast with uncertainty intervals")])], className="v-sec-title"),
                        html.Div([
                            html.Div([html.Label("Forecast horizon", className="v-tiny-label"),
                                      html.Div(_select("filter-forecast-horizon",
                                                       [{"label": f"{h} days", "value": h} for h in HORIZON_OPTIONS], 30),   # 30 j : l'horizon le plus susceptible d'être servi
                                               className="v-select-box")], className="v-fc-box"),
                            html.Div([html.Label("View", className="v-tiny-label"),
                                      html.Div(_select("filter-forecast-view", [{"label": "Daily", "value": "daily"},
                                                                               {"label": "Cumulative", "value": "cum"}], "daily"),
                                               className="v-select-box")], className="v-fc-box"),
                            html.Div([html.Label("MASE", className="v-tiny-label"), html.Div("—", id="kpi-mase", className="v-fc-metric")],
                                     className="v-fc-box"),
                            html.Div([html.Label("Coverage", className="v-tiny-label"), html.Div("—", id="kpi-coverage", className="v-fc-metric")],
                                     className="v-fc-box"),
                        ], className="v-fc-controls"),
                    ], className="v-sec-head"),
                    dcc.Graph(id="chart-forecast", figure=_blank_fig(232), config={"displayModeBar": False}, style={"height": "232px"}),
                    html.Div("", id="forecast-note", className="v-chart-note", title=""),
                ], className="v-card v-forecast"),

                # ── Risk + Monte Carlo ──
                html.Div([
                    html.Div([
                        html.Div([
                            html.Div([html.Span(html.I(className="bi bi-shield-check"), className="v-ico big"),
                                      html.Div([html.H3("Risk Intelligence"), html.P("Risk score trend and alert threshold")])],
                                     className="v-sec-title"),
                            html.Div([html.Div("Current risk score", className="v-tiny-label"),
                                      html.Div([html.Span("—", id="kpi-risk-score"), html.Small(id="kpi-risk-delta")], className="v-score")],
                                     className="v-score-box"),
                        ], className="v-sec-head"),
                        dcc.Graph(id="chart-risk", figure=_blank_fig(140), config={"displayModeBar": False}, style={"height": "140px"}),
                    ], className="v-card v-half"),
                    html.Div([
                        html.Div([html.Div([html.Span(html.I(className="bi bi-dice-5"), className="v-ico big"),
                                            html.Div([html.H3("Monte Carlo Stress Testing"), html.P("Expected impact across scenarios")])],
                                           className="v-sec-title")], className="v-sec-head"),
                        dcc.Graph(id="chart-montecarlo", figure=_blank_fig(128), config={"displayModeBar": False}, style={"height": "128px"}),
                        html.Div("30-day bootstrap of recent revenue · Δ vs. base case", className="v-chart-note"),
                    ], className="v-card v-half"),
                ], className="v-row2"),

                # ── VERIS Intelligence ──
                html.Div([
                    html.Div([html.Span(html.Img(src="/assets/star-orange.svg", style={"width": "20px"}), className="v-ico big orange"),
                              html.Div([html.H3("VERIS Intelligence"), html.P("Waiting for the simulation…", id="intel-text")])],
                             className="v-sec-title"),
                ], className="v-card v-intel"),
                html.Div("", id="version-stamp", className="v-stamp"),
            ], className="v-left"),

            # ── Panneau AI Analyst ──
            html.Div([
                html.Div([
                    html.Div([html.Span(html.Img(src="/assets/star-teal.svg"), className="v-ico"),
                              html.Div([html.Div("VERIS AI Analyst", className="v-chat-title"),
                                        html.Div("Your financial copilot", className="v-muted", style={"fontSize": "12px"})])],
                             className="v-sec-title"),
                    html.Div([_DOT(), _llm_initial()[0]], id="llm-status", className=_llm_initial()[1], title=_llm_initial()[2]),
                ], className="v-chat-head"),
                html.Div(html.Div(_bubbles(chat0), id="chat-messages"), id="chat-scroll", className="v-chat-scroll"),
                html.Div([
                    html.Div([dcc.Input(id="chat-input", type="text", placeholder="Ask me anything about your simulation…",
                                        debounce=False, n_submit=0, autoComplete="off"),
                              html.Button(html.I(className="bi bi-send-fill"), id="btn-chat-send", className="v-send", title="Send")],
                             className="v-input-box"),
                    html.Div([html.I(className="bi bi-paperclip"), html.I(className="bi bi-bar-chart"),
                              html.I(className="bi bi-globe2"), html.I(className="bi bi-translate")],
                             className="v-tools", title="Not available yet"),
                ], className="v-chat-input"),
            ], className="v-chat"),
        ], className="v-main"),
    ], className="v-app")


ASSETS_DIR = Path(__file__).resolve().parent / "assets"   # chemin ABSOLU : indépendant du dossier courant et du lanceur

app: Dash = dash.Dash(
    __name__,
    assets_folder=str(ASSETS_DIR),
    external_stylesheets=[],                 # tout est embarqué dans assets/ : aucune dépendance à un CDN
    suppress_callback_exceptions=True,
    title="VERIS Enterprise",
    update_title=None,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
app.layout = serve_layout                    # callable : relu à chaque chargement de page
server = app.server

ENGINE.request(ENGINE.company, ENGINE.scenario, ENGINE.base_revenue)   # lance la génération sans bloquer le serveur


# ── Callbacks ─────────────────────────────────────────────────────────────


@callback(
    Output("base-revenue-display", "style"), Output("base-revenue-input", "style"),
    Output("btn-edit-base-revenue", "style"), Output("btn-apply-base-revenue", "style"),
    Output("btn-cancel-base-revenue", "style"), Output("base-revenue-error", "children"),
    Output("base-revenue-input", "value"),
    Input("btn-edit-base-revenue", "n_clicks"), Input("btn-apply-base-revenue", "n_clicks"),
    Input("btn-cancel-base-revenue", "n_clicks"), State("base-revenue-input", "value"),
    prevent_initial_call=True,
)
def edit_base_revenue(_edit: Any, _apply: Any, _cancel: Any, value: Any):
    """Affiche, valide ou annule l'édition du revenu mensuel de base."""
    trigger = ctx.triggered_id
    if trigger == "btn-edit-base-revenue":
        return ({"display": "none"}, {"display": "inline-block"}, {"display": "none"},
                {"display": "inline-flex"}, {"display": "inline-flex"}, "", ENGINE.base_revenue)
    if trigger == "btn-cancel-base-revenue":
        return ({"display": "inline-block"}, {"display": "none"}, {"display": "inline-flex"},
                {"display": "none"}, {"display": "none"}, "", ENGINE.base_revenue)
    try:
        normalize_base_revenue(value)
    except ValueError as exc:
        return ({"display": "none"}, {"display": "inline-block"}, {"display": "none"},
                {"display": "inline-flex"}, {"display": "inline-flex"}, str(exc), value)
    return ({"display": "inline-block"}, {"display": "none"}, {"display": "inline-flex"},
            {"display": "none"}, {"display": "none"}, "", normalize_base_revenue(value))


@callback(
    Output("engine-info", "data"), Output("boot-poll", "disabled"),
    Output("base-revenue-display", "children"),
    Input("boot-poll", "n_intervals"), Input("filter-company", "value"),
    Input("filter-scenario", "value"), Input("btn-apply-base-revenue", "n_clicks"),
    State("base-revenue-input", "value"),
)
def engine_controller(_n: Any, company: str, scenario: str, _apply: Any, base_value: Any):
    trigger = ctx.triggered_id
    if trigger == "btn-apply-base-revenue":
        try:
            base_revenue = normalize_base_revenue(base_value)
        except ValueError:
            info = ENGINE.info()
            return info, info["status"] != "loading", no_update
        ENGINE.request(company or ENGINE.company, scenario or ENGINE.scenario, base_revenue)
    elif trigger in ("filter-company", "filter-scenario") and company and scenario:
        ENGINE.request(company, scenario, ENGINE.base_revenue)
    info = ENGINE.info()
    return info, info["status"] != "loading", f"${info['base_revenue']:,.0f}"


def _sim_store_payload(tick: Any = None) -> Dict[str, Any]:
    return {"jour_courant": ENGINE.jour, "playing": ENGINE.playing, "tick_result": tick, "gen_id": ENGINE.gen_id}


@callback(
    Output("sim-store", "data"), Output("play-interval", "disabled"), Output("jump-day", "value"),
    Input("btn-play", "n_clicks"), Input("btn-pause", "n_clicks"), Input("btn-reset", "n_clicks"),
    Input("play-interval", "n_intervals"), Input("engine-info", "data"), Input("jump-day", "value"),
    State("sim-store", "data"),
    prevent_initial_call=True,
)
def control_simulation(_p, _pa, _r, _n, info, jump, store):
    """Lecture / pause / redémarrage / saut. L'état (jour courant, en lecture ?) est tenu côté serveur sous verrou :
    la valeur « playing » renvoyée au navigateur est TOUJOURS la valeur courante du serveur, jamais celle
    qu'un callback en retard avait lue avant le clic sur Pause."""
    trig = ctx.triggered_id
    nu = no_update
    with ENGINE.play_lock:
        if trig == "engine-info":                         # le navigateur ne connaît pas encore ce jeu de données
            if (store or {}).get("gen_id") != info.get("gen_id"):
                return _sim_store_payload(), not ENGINE.playing, nu     # (la remise à zéro est faite par _activate)
            return nu, nu, nu
        sim = ENGINE.sim
        if info.get("status") != "ready" or sim is None:
            return nu, nu, nu
        if trig == "jump-day":                            # saut direct à un jour (numéro affiché, 1-based)
            if not jump or str(jump) == "0":
                return nu, nu, nu
            ENGINE.jour = max(0, min(int(jump) - 1, sim.n_dates - 1))
            return _sim_store_payload(), not ENGINE.playing, "0"
        if trig == "btn-reset":
            ENGINE.jour, ENGINE.playing = -1, False
            return _sim_store_payload(), True, nu
        if trig == "btn-pause":
            ENGINE.playing = False
            return _sim_store_payload((store or {}).get("tick_result")), True, nu
        if trig == "btn-play":
            if ENGINE.jour >= sim.n_dates - 1:            # simulation terminée -> on recommence
                ENGINE.jour = -1
            ENGINE.playing = True
        elif trig == "play-interval" and not ENGINE.playing:
            return nu, True, nu                           # un tick tardif ne peut JAMAIS relancer la lecture

        try:
            ENGINE.jour, tick = memory_tick(sim, ENGINE.jour)
            if ENGINE.jour >= sim.n_dates - 1:
                ENGINE.playing = False
        except StopIteration:
            ENGINE.playing, tick = False, None
        return _sim_store_payload(tick), not ENGINE.playing, nu


_OUT_IDS = [
    "status-dot.className", "status-text.children", "day-display.children",
    "banner.className", "banner-text.children", "regime-dot.className", "kpi-regime.children", "kpi-regime.className",
    "kpi-pstress.children", "spark-stress.figure",
    "kpi-cumulative.children", "kpi-cumulative-delta.children",
    "kpi-daily.children", "kpi-daily-delta.children",
    "kpi-orders.children", "kpi-orders-delta.children", "kpi-orders-sub.children",
    "kpi-var.children", "kpi-var-delta.children", "kpi-es.children", "kpi-es-delta.children",
    "kpi-dd.children", "kpi-dd-delta.children",
    "kpi-mase.children", "kpi-coverage.children", "chart-forecast.figure", "forecast-note.children", "forecast-note.title",
    "forecast-badge.children", "forecast-badge.className", "forecast-badge.title", "version-stamp.children",
    "kpi-risk-score.children", "kpi-risk-delta.children", "chart-risk.figure", "chart-montecarlo.figure",
    "intel-text.children",
]


def _idle_values() -> Dict[str, Any]:
    """Valeurs « vides » de tous les champs : évite d'afficher des chiffres de l'ancien dataset pendant un chargement."""
    v: Dict[str, Any] = {k: "—" for k in _OUT_IDS if k.endswith(".children")}
    for k in ("kpi-cumulative-delta", "kpi-daily-delta", "kpi-orders-delta", "kpi-var-delta", "kpi-es-delta", "kpi-dd-delta",
              "kpi-pstress", "kpi-orders-sub", "kpi-risk-delta", "banner-text"):
        v[k + ".children"] = ""
    v.update({"regime-dot.className": "v-dot", "kpi-regime.className": "v-regime-value",
              "intel-text.children": "Waiting for the simulation…", "forecast-note.children": "", "forecast-note.title": "", "forecast-badge.children": "HEURISTIC", "forecast-badge.className": "v-badge off", "forecast-badge.title": "", "version-stamp.children": f"VERIS UI v{UI_VERSION}", "spark-stress.figure": _spark_fig([]),
              "chart-forecast.figure": _blank_fig(232), "chart-risk.figure": _blank_fig(140),
              "chart-montecarlo.figure": _blank_fig(128), "banner.className": "v-banner"})
    return v


def _outputs(values: Dict[str, Any]) -> List[Any]:
    merged = _idle_values()
    merged.update(values)
    return [merged.get(k, no_update) for k in _OUT_IDS]


@callback(
    [Output(*oid.split(".")) for oid in _OUT_IDS],
    Input("sim-store", "data"), Input("filter-forecast-horizon", "value"), Input("engine-info", "data"),
    Input("filter-forecast-view", "value"), Input("idle-refresh", "n_intervals"),
)
def refresh_dashboard(store: Dict[str, Any], horizon: Any, info: Dict[str, Any], view: Any, _idle: Any = None):
    horizon = int(horizon or 90)
    cumulative = view != "daily"
    status = info.get("status")

    # ─ Données pas prêtes : on l'affiche clairement au lieu de rester muet
    if status in ("loading", "idle", "error") or ENGINE.sim is None:
        base = {
            "status-dot.className": "v-dot err" if status == "error" else "v-dot wait",
            "status-text.children": "Error" if status == "error" else "Generating data…",
            "day-display.children": "—",
            "banner.className": "v-banner show" + (" error" if status == "error" else ""),
            "banner-text.children": (f"Could not generate data: {info.get('error')}" if status == "error"
                                     else f"Generating {info.get('company')} / {info.get('scenario')} simulation data… "
                                          f"{info.get('elapsed', 0):.0f}s (the dashboard activates by itself)"),
            "spark-stress.figure": _spark_fig([]), "chart-forecast.figure": _blank_fig(232),
            "chart-risk.figure": _blank_fig(140), "chart-montecarlo.figure": _blank_fig(128),
        }
        return _outputs(base)

    sim = ENGINE.sim
    stale = (store or {}).get("gen_id") != info.get("gen_id")
    jour = -1 if (stale or not store) else int(store.get("jour_courant", -1))
    tick = None if jour < 0 else store.get("tick_result")
    snap = dashboard_snapshot(sim, jour, tick, horizon_forecast=horizon)
    total = int(sim.n_dates)

    # ─ Prévisions RÉELLES précalculées (lecture seule : aucun entraînement ici)
    fstore = ENGINE.forecasts
    fan, realized, partial = None, None, None
    if fstore is not None:
        fstore.set_playhead(jour)
        fstore.prioritize(horizon)
        if jour >= 0:
            fan = build_model_fan(fstore, jour, horizon, snap["ca_history"])
            if fan is not None and fan.get("partial"):
                partial, fan = fan, None                 # prédit, mais pas encore sur toute la fenêtre : on le dit
            elif fan is not None:
                realized = fstore.realized_metrics(horizon, jour, snap["ca_history"])

    if jour < 0:
        pill, dot, day_txt = "Ready", "v-dot", f"Day 0 / {total}"
    elif jour >= total - 1:
        pill, dot, day_txt = "Simulation complete", "v-dot", f"Day {jour + 1} / {total}"
    elif (store or {}).get("playing"):
        pill, dot, day_txt = "Simulation running", "v-dot on", f"Day {jour + 1} / {total}"
    else:
        pill, dot, day_txt = "Paused", "v-dot wait", f"Day {jour + 1} / {total}"

    started = jour >= 0
    risk = float(snap["risk_score"])
    d = snap["deltas"]
    risk_hist = snap.get("risk_scores") or []
    risk_delta = (risk - risk_hist[-31]) if len(risk_hist) > 31 else None
    if fan is not None:
        # Mesures hors-échantillon du VRAI modèle ; « — » tant que < 4 prévisions sont mûres.
        # (On n'affiche jamais ici les chiffres de la projection simple à côté d'un éventail du modèle.)
        mase, cov = (realized or {}).get("mase"), (realized or {}).get("coverage")
    else:
        mase, cov = snap.get("heuristic_mase"), snap.get("heuristic_coverage")

    if started:
        n_alerts = int(risk >= RISK_ALERT_THRESHOLD)
        intel = (f"{n_alerts} alert{'s' if n_alerts != 1 else ''} · Risk score {risk:.2f} "
                 f"({'above' if risk >= RISK_ALERT_THRESHOLD else 'below'} the {RISK_ALERT_THRESHOLD:.2f} threshold) · "
                 f"regime {snap['regime_label'].lower()}")
    else:
        intel = "Press play to start the simulation."

    note_visible, note_detail = _forecast_note(fstore, fan, horizon, jour, cumulative, realized, partial)
    badge = _forecast_badge(fstore, fan, partial, horizon, jour)
    vals = {
        "status-dot.className": dot, "status-text.children": pill, "day-display.children": day_txt,
        "banner.className": "v-banner", "banner-text.children": "",
        "regime-dot.className": "v-dot on" if risk < 0.35 else ("v-dot wait" if risk < RISK_ALERT_THRESHOLD else "v-dot err"),
        "kpi-regime.children": snap["regime_label"] if started else "—",
        "kpi-regime.className": "v-regime-value " + (_tone(risk) if started else ""),
        "kpi-pstress.children": [f"P(Stress) ", html.B(f"{snap['prob_stress'] * 100:.1f}%", className=_tone(snap["prob_stress"]))] if started else "",
        "spark-stress.figure": _spark_fig(snap.get("stress_series") or []),
        "kpi-cumulative.children": _money(snap["cumulative_revenue"]) if started else "—",
        "kpi-cumulative-delta.children": _delta(d["cumulative"], "up"),
        "kpi-daily.children": _money(snap["revenue"]) if started else "—",
        "kpi-daily-delta.children": _delta(d["daily"], "up"),
        "kpi-orders.children": _compact(snap["orders_count"]) if started else "—",
        "kpi-orders-delta.children": _delta(d["orders"], "up"),
        "kpi-orders-sub.children": f"{_compact(snap['clients_count'])} clients" if started else "",
        "kpi-var.children": _pct(snap["var_95"]), "kpi-var-delta.children": _delta(d["var_95"], "down"),
        "kpi-es.children": _pct(snap["es_95"]), "kpi-es-delta.children": _delta(d["es_95"], "down"),
        "kpi-dd.children": _pct(snap["max_drawdown"]), "kpi-dd-delta.children": _delta(d["max_drawdown"], "down"),
        "kpi-mase.children": "—" if mase is None else f"{mase:.2f}",
        "kpi-coverage.children": "—" if cov is None else f"{cov * 100:.1f}%",
        "chart-forecast.figure": _forecast_fig(snap, horizon, fan, "cum" if cumulative else "daily"),
        "forecast-note.children": note_visible, "forecast-note.title": note_detail,
        "forecast-badge.children": badge[0], "forecast-badge.className": badge[1], "forecast-badge.title": badge[2],
        "version-stamp.children": _version_stamp(),
        "kpi-risk-score.children": f"{risk:.2f}" if started else "—",
        "kpi-risk-delta.children": ("" if risk_delta is None else
                                    html.Span("0.00", className="flat") if abs(risk_delta) < 0.005 else
                                    html.Span(f"{'↓' if risk_delta < 0 else '↑'} {risk_delta:+.2f}",
                                              className="up-bad" if risk_delta > 0 else "up-good")),
        "chart-risk.figure": _risk_fig(snap),
        "chart-montecarlo.figure": _mc_fig(snap["monte_carlo_deltas"]),
        "intel-text.children": intel,
    }
    return _outputs(vals)


@callback(
    Output("chat-store", "data"), Output("chat-messages", "children"), Output("chat-input", "value"),
    Output("llm-status", "children"), Output("llm-status", "className"), Output("llm-status", "title"),
    Input("btn-chat-send", "n_clicks"), Input("chat-input", "n_submit"),
    State("chat-input", "value"), State("chat-store", "data"), State("sim-store", "data"),
    prevent_initial_call=True,
)
def handle_chat(_clicks, _submit, question, chat_data, sim_store):
    question = (question or "").strip()
    if not question:
        return (no_update,) * 6
    llm_status = (no_update, no_update, no_update)
    chat_data = list(chat_data or [])
    sim = ENGINE.sim
    if sim is None:
        chat_data += [{"role": "user", "content": question, "time": _now_hhmm()},
                      {"role": "assistant", "content": "The simulation data is still being generated — try again in a moment.",
                       "time": _now_hhmm()}]
        return chat_data, _bubbles(chat_data), "", no_update, no_update, no_update

    jour = int((sim_store or {}).get("jour_courant", -1))
    snap = dashboard_snapshot(sim, jour, (sim_store or {}).get("tick_result"))
    prior = _deserialize(chat_data)
    # Le chat lit les MÊMES prévisions de modèle que le graphique (cache précalculé) : famille, horizon, métriques réalisées,
    # et surtout les horizons « non servis » avec leur raison — il ne doit jamais présenter une projection comme un modèle.
    model_forecast = None
    if ENGINE.forecasts is not None and jour >= 0:
        try:
            model_forecast = model_forecast_summary(ENGINE.forecasts, jour, snap.get("ca_history"))
        except Exception:  # noqa: BLE001 — le chat reste utilisable sans ce bloc
            model_forecast = None
    initial: VerisAgentState = {
        "daily_data": {"ca_history": snap.get("ca_history", [])},
        "messages": prior,
        "user_question": question,
        "current_date": snap.get("current_date", ""),
        "risk_metrics": snap.get("risk_metrics"),
        "model_forecast": model_forecast,
    }
    try:
        result = _AGENT.invoke(initial, simulator_tick_result=snap.get("tick_result"), run_chat=True, user_question=question)
        updated = _serialize(result.get("messages") or [], chat_data)
        if result.get("chat_source") == "groq":
            llm_status = ([_DOT(), "Groq · connected"], "v-chat-online on",
                          f"The last answer was generated by Groq (model {_CFG.default_model}).")
        else:                                    # Groq n'a PAS répondu : on le dit, avec la raison exacte
            reason = result.get("chat_error") or "unknown reason"
            llm_status = ([_DOT(), "Local mode · Groq not used"], "v-chat-online err",
                          f"Groq did not answer: {reason}. Run python -m enterprise_ui.check_llm for a full diagnostic.")
            if updated and updated[-1].get("role") == "assistant":
                updated[-1]["note"] = f"Groq was not used ({reason}). This is the local answer. Diagnostic: python -m enterprise_ui.check_llm"
    except Exception as exc:  # noqa: BLE001 — on affiche l'erreur dans le chat plutôt que de casser l'UI
        updated = chat_data + [{"role": "user", "content": question, "time": _now_hhmm()},
                               {"role": "assistant", "content": f"Unable to reach the VERIS assistant: {exc}", "time": _now_hhmm()}]
        llm_status = ([_DOT(), "Local mode · error"], "v-chat-online err", str(exc))
    return (updated, _bubbles(updated), "") + llm_status


app.clientside_callback(
    """function(children) {
        setTimeout(function () { var el = document.getElementById('chat-scroll'); if (el) { el.scrollTop = el.scrollHeight; } }, 80);
        return window.dash_clientside.no_update;
    }""",
    Output("chat-scroll", "title"), Input("chat-messages", "children"),
)


if __name__ == "__main__":
    print(f"VERIS dashboard → http://127.0.0.1:8050  (generating {ENGINE.days} days of data in the background…)")
    app.run(debug=False, host="127.0.0.1", port=8050)

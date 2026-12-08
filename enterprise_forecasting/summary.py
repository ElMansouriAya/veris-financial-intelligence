"""Résumé des prévisions du modèle, partagé par le chat (multi-agent) et l'API.

Un seul endroit transforme le contenu du cache en un résumé structuré + des phrases prêtes à être lues par un
humain ou injectées dans le contexte d'un LLM. Principes :
  * jamais plus que ce que le modèle a prédit : un horizon dont aucun modèle ne passe la porte de qualité est
    déclaré « NOT_SERVED » avec sa raison, jamais remplacé en silence par une projection ;
  * toujours les métriques RÉALISÉES (prédictions passées vs CA observé), jamais celles de la sélection ;
  * on ne lit que ce qui est connu au jour demandé (aucune donnée postérieure).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from enterprise_forecasting.store import MIN_MATURED_FOR_METRICS
from enterprise_ui.model_fan import build_model_fan

LIMITS = (
    "Each model predicts the revenue of a single day, h days ahead. The curve of the next h days is made of the h "
    "most recent daily predictions, each issued h days earlier (not re-forecast today).",
    "Revenue figures come from a simulated company, not from real business data.",
)


def _fmt(v: Optional[float], nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def model_forecast_summary(model: Any, day: int, ca_history: Optional[Sequence[float]] = None,
                           horizons: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Résumé des prévisions du modèle vues du jour `day` (0-based). `model` : ForecastStore ou ForecastReader."""
    arr = np.asarray(model.ca[: day + 1] if ca_history is None else ca_history[: day + 1], dtype=float)
    last7 = float(arr[-7:].mean()) if len(arr) else 0.0
    out: Dict[str, Any] = {
        "status": "NO_MODEL_FORECAST", "source": "trained_models_one_prediction_per_day",
        "as_of_day": int(day) + 1, "as_of_date": str(model.dates[day].date()),
        "last_7d_mean_ca": round(last7, 2), "horizons": {}, "limits": list(LIMITS),
    }
    lines: List[str] = []
    served_families: List[str] = []

    for h in sorted(horizons or model.horizons):
        sel = model._selection.get(h)
        entry: Dict[str, Any] = {"horizon": int(h)}
        if sel is None:
            entry.update(status="PENDING", reason="model selection not run yet")
            lines.append(f"+{h} d: model selection not run yet.")
        elif sel.get("status") == "INSUFFICIENT_DATA":
            entry.update(status="NOT_SERVED", reason="insufficient_history")
            lines.append(f"+{h} d: not enough history to train a model for this horizon.")
        elif not sel.get("passed_gate"):
            entry.update(status="NOT_SERVED", reason="quality_gate_failed", best_candidate=sel.get("family"),
                         selection_mase=sel.get("mase"), selection_coverage=sel.get("coverage"))
            lines.append(f"+{h} d: NO model passes the quality gate (best candidate {sel.get('family')}: MASE "
                         f"{_fmt(sel.get('mase'), 3)}, 90% coverage {_fmt(sel.get('coverage'), 3)}); no model forecast is served.")
        else:
            fan = build_model_fan(model, day, h, arr)
            if fan is None:
                entry.update(status="WARMING_UP", family=sel.get("family"), reason="no_prediction_yet")
                lines.append(f"+{h} d: model {sel.get('family')} selected, no prediction available yet.")
            elif fan["partial"]:
                entry.update(status="PARTIAL", family=sel.get("family"), covered_days=fan["covered"],
                             full_window_from_day=fan["first_full_day"] + 2)
                lines.append(f"+{h} d: model {sel.get('family')} covers {fan['covered']}/{h} of the next days; "
                             f"the full window is available from day {fan['first_full_day'] + 2}.")
            else:
                d = fan["daily"]
                mean_p50 = float(np.mean(d["p50"]))
                realized = model.realized_metrics(h, day, arr)
                entry.update(
                    status="SERVED", family=fan["family"], retrained_day=fan["as_of_day"] + 1,
                    next_days={"mean_daily_p50": round(mean_p50, 2), "sum_p50": round(float(np.sum(d["p50"])), 2),
                               "mean_daily_p05": round(float(np.mean(d["p05"])), 2),
                               "mean_daily_p95": round(float(np.mean(d["p95"])), 2),
                               "vs_last_7d_pct": round((mean_p50 / last7 - 1) * 100, 1) if last7 > 0 else None},
                    latest_prediction={"target_day": day + h + 1, "p05": round(d["p05"][-1], 2),
                                       "p50": round(d["p50"][-1], 2), "p95": round(d["p95"][-1], 2)},
                    p50=round(mean_p50, 2), realized=realized)
                served_families.append(fan["family"])
                met = (f"realized over the last {realized['n']} days: MASE {_fmt(realized['mase'], 2)}, "
                       f"90% coverage {_fmt(realized['coverage'], 2)}"
                       if realized["n"] >= MIN_MATURED_FOR_METRICS and realized["mase"] is not None
                       else f"realized metrics not available yet ({realized['n']}/{MIN_MATURED_FOR_METRICS} matured days)")
                pct = entry["next_days"]["vs_last_7d_pct"]
                lines.append(
                    f"+{h} d ({fan['family']}, retrained day {fan['as_of_day'] + 1}): over the next {h} days the median "
                    f"daily revenue averages {mean_p50:,.0f} $/day"
                    + (f" ({pct:+.1f}% vs the last 7 days' mean of {last7:,.0f} $)" if pct is not None else "")
                    + f", {entry['next_days']['sum_p50']:,.0f} $ in total; {met}.")
        out["horizons"][str(h)] = entry

    if served_families:
        out["status"] = "COMPUTED_MODEL"
        out["champion_model_family"] = served_families[0]
    out["summary_lines"] = lines
    # La consigne ci-dessous s'adresse au LLM uniquement : elle n'apparaît pas dans `summary_lines` (lues par l'utilisateur).
    rule = ("Instruction: for any horizon marked NOT served / not available, never present a projection as a model forecast; "
            "say that no model is served for it.")
    out["llm_text"] = "\n".join(["Trained-model forecasts (by horizon):"] + [f"- {l}" for l in lines] + [rule] +
                                ["Limits:"] + [f"- {l}" for l in LIMITS])
    return out

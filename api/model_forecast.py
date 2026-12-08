"""Endpoints des prévisions de modèle PRÉCALCULÉES — lecture seule, quelques millisecondes.

Contrairement à `/api/v1/pipeline/run-all` (qui regénère les données et ré-entraîne les modèles à chaque appel,
environ 2 minutes), ces endpoints lisent le cache que le dashboard et `python -m enterprise_ui.warmup` remplissent :
  * aucune génération de données, aucun entraînement dans une requête ;
  * le même cache que le dashboard et le chat : mêmes chiffres partout ;
  * un horizon dont aucun modèle ne passe la porte de qualité est déclaré « non servi » avec sa raison.

Convention : `day` est l'indice 0-based du jour de simulation (jour 0 = premier jour) ; on peut passer `date` à la place.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from enterprise_forecasting.store import CacheWithoutCalendar, ForecastReader
from enterprise_forecasting.summary import model_forecast_summary
from enterprise_ui import state as ui_state
from enterprise_ui.model_fan import build_model_fan

router = APIRouter(prefix="/api/v1/model-forecast", tags=["model-forecast (précalculé, lecture seule)"])

COMPANIES = ("retail", "saas", "services", "industrie")
SCENARIOS = ("pessimiste", "realiste", "optimiste")

_READERS: Dict[Path, ForecastReader] = {}
_READERS_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


# ── Accès au cache ─────────────────────────────────────────────────────────


def _validated_base_revenue(value: float) -> float:
    try:
        return ui_state.normalize_base_revenue(value)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _path(company: str, scenario: str, days: int, base_revenue: float = ui_state.BASE_REVENUE) -> Path:
    return ui_state.cache_path_for(company, scenario, days, base_revenue)


def _hint(company: str, scenario: str, days: int, base_revenue: float = ui_state.BASE_REVENUE) -> str:
    return (f"No forecast cache for {company}/{scenario}/{days} days. Run "
            f"`python -m enterprise_ui.warmup --company {company} --scenario {scenario} --days {days} "
            f"--base-revenue {base_revenue:g}` "
            f"or POST /api/v1/model-forecast/precompute.")


def _reader(
    company: str,
    scenario: str,
    days: int,
    base_revenue: float = ui_state.BASE_REVENUE,
) -> ForecastReader:
    if company not in COMPANIES:
        raise HTTPException(422, f"company must be one of {COMPANIES}")
    if scenario not in SCENARIOS:
        raise HTTPException(422, f"scenario must be one of {SCENARIOS}")
    path = _path(company, scenario, days, base_revenue)
    with _READERS_LOCK:
        rd = _READERS.get(path)
        try:
            if rd is None:
                rd = _READERS[path] = ForecastReader(path)
            else:
                rd.reload_if_changed()
        except FileNotFoundError:
            raise HTTPException(404, _hint(company, scenario, days, base_revenue))
        except CacheWithoutCalendar:
            raise HTTPException(409, "This cache was created by an older version (no calendar / revenue stored). "
                                     "Open the dashboard or re-run the warm-up once to upgrade it.")
        return rd


def _resolve_day(rd: ForecastReader, day: Optional[int], date: Optional[str], default: int) -> int:
    if date is not None:
        d = rd.day_for_date(date)
        if d is None:
            raise HTTPException(422, f"date {date} is outside the simulation ({rd.dates[0].date()} .. {rd.dates[-1].date()})")
        return d
    if day is None:
        return default
    if not 0 <= day < rd.n_days:
        raise HTTPException(422, f"day must be in [0, {rd.n_days - 1}]")
    return int(day)


def _latest_origin_day(rd: ForecastReader, horizons: Optional[List[int]] = None) -> int:
    """Dernier jour d'origine pour lequel un modèle servi a une prédiction (jour 0 si aucune)."""
    best = 0
    for h in horizons or rd.horizons:
        if rd.is_served(h):
            roll = rd.rolling(h, rd.n_days - 1)
            if roll:
                best = max(best, max(roll) - h)
    return best


def _date_of(rd: ForecastReader, idx: int) -> str:
    return str((pd.Timestamp(rd.dates[0]) + pd.Timedelta(days=int(idx))).date())


# ── Lecture ─────────────────────────────────────────────────────────────────


@router.get("/status", summary="État du cache de prévisions (horizons servis, modèle choisi, points de contrôle)")
def model_forecast_status(
    company: str = "retail",
    scenario: str = "realiste",
    days: int = Query(1500, ge=30),
    base_revenue: float = Query(ui_state.BASE_REVENUE, gt=0),
) -> Dict[str, Any]:
    base_revenue = _validated_base_revenue(base_revenue)
    path = _path(company, scenario, days, base_revenue)
    job = _JOBS.get(f"{company}|{scenario}|{days}|{base_revenue:g}")
    if not path.exists():
        return {"cache_found": False, "company": company, "scenario": scenario, "days": days,
                "base_revenue": base_revenue, "precompute": job, "hint": _hint(company, scenario, days, base_revenue)}
    try:
        rd = _reader(company, scenario, days, base_revenue)
    except HTTPException as exc:
        return {"cache_found": True, "usable": False, "detail": exc.detail, "precompute": job}
    st = rd.status()
    return {"cache_found": True, "usable": True, "company": company, "scenario": scenario, "days": days,
            "base_revenue": base_revenue,
            "n_days": st["n_days"], "first_date": str(rd.dates[0].date()), "last_date": str(rd.dates[-1].date()),
            "horizons": {str(h): v for h, v in st["horizons"].items()}, "precompute": job}


@router.get("/summary", summary="Résumé des prévisions du modèle à un jour donné (le même que celui lu par le chat)")
def model_forecast_summary_endpoint(company: str = "retail", scenario: str = "realiste", days: int = Query(1500, ge=30),
                                    day: Optional[int] = None, date: Optional[str] = None,
                                    base_revenue: float = Query(ui_state.BASE_REVENUE, gt=0)) -> Dict[str, Any]:
    base_revenue = _validated_base_revenue(base_revenue)
    rd = _reader(company, scenario, days, base_revenue)
    d = _resolve_day(rd, day, date, default=_latest_origin_day(rd))
    out = model_forecast_summary(rd, d)
    out.update(company=company, scenario=scenario, days=days, base_revenue=base_revenue, day=d)
    return out


@router.get("/curve", summary="Courbe jour par jour : CA réel + prédiction du modèle de chaque jour (passé et h prochains jours)")
def model_forecast_curve(company: str = "retail", scenario: str = "realiste", days: int = Query(1500, ge=30),
                         horizon: int = 30, day: Optional[int] = None, date: Optional[str] = None,
                         past_days: int = Query(90, ge=0, le=365),
                         base_revenue: float = Query(ui_state.BASE_REVENUE, gt=0)) -> Dict[str, Any]:
    """Une valeur par jour. `past` : CA réel et prédiction faite `horizon` jours plus tôt. `future` : les `horizon`
    prochains jours, chacun avec sa propre prédiction (faite `horizon` jours plus tôt). Aucune interpolation."""
    base_revenue = _validated_base_revenue(base_revenue)
    rd = _reader(company, scenario, days, base_revenue)
    if horizon not in rd.horizons:
        raise HTTPException(422, f"horizon must be one of {list(rd.horizons)}")
    d = _resolve_day(rd, day, date, default=_latest_origin_day(rd, [horizon]))
    base = {"company": company, "scenario": scenario, "days": days, "base_revenue": base_revenue,
            "horizon": horizon, "day": d,
            "date": _date_of(rd, d)}
    fan = build_model_fan(rd, d, horizon, rd.ca[: d + 1])
    if fan is None or fan.get("partial"):
        entry = model_forecast_summary(rd, d, horizons=[horizon])["horizons"][str(horizon)]
        return {**base, "available": False, "reason": entry.get("reason") or entry.get("status"), "detail": entry}

    past = [{"day": d + x, "date": _date_of(rd, d + x), "actual": a, **{k: round(fan["past"]["daily"][k][i], 2) for k in fan["past"]["daily"]}}
            for i, (x, a) in enumerate(zip(fan["past"]["x"], fan["past"]["actual"])) if -x < past_days]
    future = [{"day": d + x, "date": _date_of(rd, d + x), **{k: round(fan["daily"][k][i], 2) for k in fan["daily"]}}
              for i, x in enumerate(fan["x"])]
    return {**base, "available": True, "family": fan["family"], "retrained_day": fan["as_of_day"] + 1,
            "realized": rd.realized_metrics(horizon, d, rd.ca[: d + 1]), "past": past, "future": future,
            "notes": ["Each future day carries the prediction issued horizon days earlier, not a fresh forecast from today.",
                      "Revenue figures come from a simulated company."]}


# ── Calcul à la demande (en arrière-plan) ───────────────────────────────────


def _warm(company: str, scenario: str, days: int, through: int, base_revenue: float) -> None:
    from enterprise_ui.warmup import warm          # import tardif : charge le générateur seulement si on calcule
    warm(company, scenario, days, through, base_revenue)


def _run_job(key: str, company: str, scenario: str, days: int, through: int, base_revenue: float) -> None:
    try:
        _warm(company, scenario, days, through, base_revenue)
        state, msg = "done", "cache ready"
    except Exception as exc:  # noqa: BLE001
        state, msg = "error", f"{type(exc).__name__}: {exc}"
    with _JOBS_LOCK:
        _JOBS[key].update(state=state, message=msg, finished_at=time.time())


@router.post("/precompute", summary="Lance en arrière-plan le choix des modèles (porte de qualité) et le calcul des points de contrôle")
def model_forecast_precompute(background: BackgroundTasks, company: str = "retail", scenario: str = "realiste",
                              days: int = Query(1500, ge=30), through_day: int = Query(-1, ge=-1),
                              base_revenue: float = Query(ui_state.BASE_REVENUE, gt=0)) -> Dict[str, Any]:
    """Répond tout de suite. Le choix des modèles prend plusieurs minutes (une seule fois : le résultat est mis en cache).
    Suivre l'avancement avec GET /status. Idempotent : un calcul déjà en cours n'est pas relancé."""
    if company not in COMPANIES or scenario not in SCENARIOS:
        raise HTTPException(422, "unknown company or scenario")
    base_revenue = _validated_base_revenue(base_revenue)
    key = f"{company}|{scenario}|{days}|{base_revenue:g}"
    with _JOBS_LOCK:
        job = _JOBS.get(key)
        if job and job.get("state") == "running":
            return {"started": False, "reason": "already running", "job": job}
        _JOBS[key] = job = {"state": "running", "message": "selecting models…", "started_at": time.time(),
                            "through_day": through_day}
    background.add_task(_run_job, key, company, scenario, days, through_day, base_revenue)
    return {"started": True, "job": job,
            "status_url": f"/api/v1/model-forecast/status?company={company}&scenario={scenario}&days={days}&base_revenue={base_revenue:g}"}

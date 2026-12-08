"""API de prévisions précalculées, résumé partagé et branchement du chat sur les prévisions du modèle."""
from __future__ import annotations

import shutil
import sqlite3
import time
import types

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main
from api import model_forecast as api_mod
from enterprise_features.base import FeatureInputs
from enterprise_features.build import build_all
from enterprise_forecasting import precompute as P
from enterprise_forecasting.store import CacheWithoutCalendar, ForecastReader, ForecastStore
from enterprise_forecasting.summary import model_forecast_summary
from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_multiagent import graph as G
from enterprise_multiagent.config import MultiAgentConfig
from enterprise_ui import state as ui_state
from simulation.stream_simulator import StreamSimulator

N_DAYS = 330


@pytest.fixture(scope="module")
def world():
    ds = generate(EnterpriseProfile(type_entreprise="retail", seed=42, horizon_simulation_jours=N_DAYS))
    sim = StreamSimulator(dataset_complet=ds, engine_postgres=None)
    return sim, build_all(FeatureInputs.from_dataset(ds))


def _weekly(i):
    return 1000.0 + 3.0 * i + 150.0 * np.sin(2 * np.pi * i / 7)


def _put_run(store, h, d, p50s, spread=200.0):
    origins = [{"date": str(store.dates[d + i].date()), "p05": max(m - spread, 0.0), "p10": max(m - 0.7 * spread, 0.0),
                "p25": max(m - 0.4 * spread, 0.0), "p50": m, "p75": m + 0.4 * spread, "p90": m + 0.7 * spread,
                "p95": m + spread} for i, m in enumerate(p50s)]
    rec = {"horizon": h, "family": "xgboost", "as_of": origins[0]["date"], "origins": origins,
           **{k: origins[0][k] for k in P.QUANTILE_KEYS}}
    store._points[h][d] = rec
    store._sorted_days[h] = sorted(store._points[h])
    store._save_point(h, d, rec)


def _build_cache(world, scenario="realiste", poison_after=None):
    """Cache synthétique : +30 j servi, +90 j refusé par la porte, +180 j sans assez d'historique."""
    sim, fs = world
    path = ui_state.cache_path_for("retail", scenario, N_DAYS)
    store = ForecastStore(fs, sim.dates, cache_path=path, horizons=(30, 90, 180))
    for h, sel in ((30, {"horizon": 30, "status": "SERVED", "family": "xgboost", "passed_gate": True, "mase": 0.775, "coverage": 0.906}),
                   (90, {"horizon": 90, "status": "GATE_FAILED_NOT_SERVED", "family": "lightgbm", "passed_gate": False, "mase": 0.809, "coverage": 0.937}),
                   (180, {"horizon": 180, "status": "INSUFFICIENT_DATA", "family": None, "passed_gate": False})):
        store._selection[h] = sel
        store._save_selection(h, sel)
    for d in range(210, 301, 7):
        _put_run(store, 30, d, [_weekly(d + i) for i in range(7)])
    if poison_after is not None:                      # points « du futur » avec des valeurs aberrantes
        for d in range(poison_after + 1, 330 - 7, 7):
            _put_run(store, 30, d, [99999.0] * 7)
    return store


@pytest.fixture()
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_state, "CACHE_DIR", tmp_path)
    api_mod._READERS.clear()
    api_mod._JOBS.clear()
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("l'API ne doit JAMAIS générer de données"))
    monkeypatch.setattr(main, "generate", boom)
    return tmp_path


@pytest.fixture()
def client(cache_dir):
    return TestClient(main.app)


Q = dict(company="retail", scenario="realiste", days=N_DAYS)


# ── Lecteur ────────────────────────────────────────────────────────────────


def test_reader_gives_the_same_answers_as_the_store(world, cache_dir):
    store = _build_cache(world)
    rd = ForecastReader(ui_state.cache_path_for("retail", "realiste", N_DAYS))
    assert rd.rolling(30, 300) == store.rolling(30, 300)
    assert rd.is_served(30) and not rd.is_served(90) and not rd.is_served(180)
    np.testing.assert_allclose(rd.ca, store.ca, atol=0.01)                       # CA réel persisté (arrondi au centime)
    assert rd.n_days == N_DAYS and str(rd.dates[0].date()) == str(store.dates[0].date())


def test_reader_rejects_a_cache_without_calendar(tmp_path):
    p = tmp_path / "old.sqlite"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE selection(horizon INTEGER PRIMARY KEY, payload TEXT);"
                      "CREATE TABLE checkpoints(horizon INTEGER, day INTEGER, payload TEXT, PRIMARY KEY(horizon, day));")
    con.commit(); con.close()
    with pytest.raises(CacheWithoutCalendar):
        ForecastReader(p)


# ── API ────────────────────────────────────────────────────────────────────


def test_status_without_cache_explains_how_to_create_it(client):
    j = client.get("/api/v1/model-forecast/status", params=Q).json()
    assert j["cache_found"] is False and "warmup" in j["hint"]


def test_status_reports_each_horizon(client, world):
    _build_cache(world)
    j = client.get("/api/v1/model-forecast/status", params=Q).json()
    assert j["usable"] and j["n_days"] == N_DAYS
    assert {h: v["state"] for h, v in j["horizons"].items()} == {"30": "serving", "90": "gate_failed", "180": "insufficient"}
    assert j["horizons"]["30"]["family"] == "xgboost" and j["horizons"]["30"]["n_checkpoints"] == 13


def test_curve_has_one_distinct_value_per_day_and_never_generates_data(client, world):
    store = _build_cache(world)
    t0 = time.time()
    r = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "day": 300})
    assert r.status_code == 200 and time.time() - t0 < 3.0                      # lecture seule : pas de calcul
    j = r.json()
    assert j["available"] and j["family"] == "xgboost" and len(j["future"]) == 30
    assert [f["day"] for f in j["future"]] == list(range(301, 331))
    p50 = np.array([f["p50"] for f in j["future"]])
    np.testing.assert_allclose(p50, [_weekly(o) for o in range(271, 301)], atol=0.01)       # exactement les prédictions stockées
    assert np.ptp(np.diff(p50, 2)) > 1.0                                                      # pas une droite
    for f in j["future"]:
        assert f["p05"] <= f["p25"] <= f["p50"] <= f["p75"] <= f["p95"]
    assert len(j["past"]) == 61 and j["past"][-1]["day"] == 300
    assert j["past"][-1]["actual"] == pytest.approx(float(store.ca[300]), abs=0.01)
    assert j["realized"]["n"] == 61 and j["realized"]["mase"] is not None
    assert any("simulated" in n for n in j["notes"])


def test_curve_past_days_limits_the_history(client, world):
    _build_cache(world)
    j = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "day": 300, "past_days": 10}).json()
    assert len(j["past"]) == 10


def test_curve_for_a_refused_horizon_says_why(client, world):
    _build_cache(world)
    j = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 90, "day": 300}).json()
    assert j["available"] is False and j["reason"] == "quality_gate_failed" and j["detail"]["selection_mase"] == pytest.approx(0.809)
    j = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 180, "day": 300}).json()
    assert j["available"] is False and j["reason"] == "insufficient_history"


def test_curve_partial_coverage_is_reported_not_faked(client, world):
    _build_cache(world)
    j = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "day": 225}).json()   # origines 210..225 seulement
    assert j["available"] is False and j["detail"]["status"] == "PARTIAL" and j["detail"]["covered_days"] == 16


def test_default_day_is_the_latest_one_with_predictions(client, world):
    _build_cache(world)
    j = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30}).json()
    assert j["available"] and j["day"] >= 270


def test_date_parameter_is_equivalent_to_day(client, world):
    store = _build_cache(world)
    date = str(store.dates[300].date())
    a = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "day": 300}).json()
    b = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "date": date}).json()
    assert a["future"] == b["future"] and b["day"] == 300


@pytest.mark.parametrize("params,code", [
    (dict(horizon=45, day=300), 422), (dict(horizon=30, day=9999), 422), (dict(horizon=30, day=-1), 422),
    (dict(horizon=30, date="1999-01-01"), 422), (dict(horizon=30, day=300, company="nope"), 422),
    (dict(horizon=30, day=300, scenario="nope"), 422),
])
def test_invalid_requests_are_rejected(client, world, params, code):
    _build_cache(world)
    assert client.get("/api/v1/model-forecast/curve", params={**Q, **params}).status_code == code


def test_missing_and_outdated_caches_have_clear_errors(client, world, cache_dir):
    r = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "day": 10})
    assert r.status_code == 404 and "warmup" in r.json()["detail"]
    old = ui_state.cache_path_for("retail", "realiste", N_DAYS)
    con = sqlite3.connect(old)
    con.executescript("CREATE TABLE selection(horizon INTEGER PRIMARY KEY, payload TEXT);"
                      "CREATE TABLE checkpoints(horizon INTEGER, day INTEGER, payload TEXT, PRIMARY KEY(horizon, day));")
    con.commit(); con.close()
    api_mod._READERS.clear()
    r = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "day": 10})
    assert r.status_code == 409 and "older version" in r.json()["detail"]


def test_summary_endpoint_matches_the_shared_summary(client, world):
    _build_cache(world)
    j = client.get("/api/v1/model-forecast/summary", params={**Q, "day": 300}).json()
    assert j["status"] == "COMPUTED_MODEL" and j["day"] == 300
    assert j["horizons"]["30"]["status"] == "SERVED" and j["horizons"]["90"]["reason"] == "quality_gate_failed"
    assert j["horizons"]["180"]["reason"] == "insufficient_history"


def test_nothing_after_the_requested_day_is_ever_read(client, world):
    """Même requête, deux caches : l'un contient en plus des points « du futur » aberrants. Le résultat doit être identique."""
    _build_cache(world, "realiste")
    _build_cache(world, "optimiste", poison_after=300)
    a = client.get("/api/v1/model-forecast/summary", params={**Q, "day": 300}).json()
    b = client.get("/api/v1/model-forecast/summary", params={**Q, "scenario": "optimiste", "day": 300}).json()
    assert a["horizons"]["30"]["next_days"] == b["horizons"]["30"]["next_days"]
    assert a["horizons"]["30"]["realized"] == b["horizons"]["30"]["realized"]
    ca = client.get("/api/v1/model-forecast/curve", params={**Q, "horizon": 30, "day": 300}).json()["future"]
    cb = client.get("/api/v1/model-forecast/curve", params={**Q, "scenario": "optimiste", "horizon": 30, "day": 300}).json()["future"]
    assert ca == cb


def test_reader_reloads_when_the_cache_is_updated(client, world):
    store = _build_cache(world)
    assert client.get("/api/v1/model-forecast/status", params=Q).json()["horizons"]["30"]["n_checkpoints"] == 13
    time.sleep(1.1)
    _put_run(store, 30, 308, [_weekly(308 + i) for i in range(7)])
    assert client.get("/api/v1/model-forecast/status", params=Q).json()["horizons"]["30"]["n_checkpoints"] == 14


def test_precompute_runs_in_background_and_is_idempotent(client, monkeypatch):
    calls = []
    monkeypatch.setattr(api_mod, "_warm", lambda *a: calls.append(a))
    r = client.post("/api/v1/model-forecast/precompute", params={**Q, "through_day": 120}).json()
    assert r["started"] is True and calls == [("retail", "realiste", N_DAYS, 120, ui_state.BASE_REVENUE)]
    default_key = f"retail|realiste|{N_DAYS}|{ui_state.BASE_REVENUE:g}"
    assert api_mod._JOBS[default_key]["state"] == "done"
    api_mod._JOBS[default_key]["state"] = "running"
    r2 = client.post("/api/v1/model-forecast/precompute", params=Q).json()
    assert r2["started"] is False and len(calls) == 1                           # pas relancé tant qu'il tourne
    assert client.post("/api/v1/model-forecast/precompute", params={**Q, "company": "nope"}).status_code == 422


def test_custom_base_revenue_uses_its_own_cache_and_precompute_job(client, monkeypatch):
    amount = 125000.0
    status = client.get("/api/v1/model-forecast/status", params={**Q, "base_revenue": amount}).json()
    assert status["cache_found"] is False
    assert status["base_revenue"] == amount
    assert "--base-revenue 125000" in status["hint"]

    calls = []
    monkeypatch.setattr(api_mod, "_warm", lambda *args: calls.append(args))
    result = client.post(
        "/api/v1/model-forecast/precompute",
        params={**Q, "base_revenue": amount, "through_day": 120},
    ).json()
    assert calls == [("retail", "realiste", N_DAYS, 120, amount)]
    assert f"base_revenue={amount:g}" in result["status_url"]
    assert api_mod._JOBS[f"retail|realiste|{N_DAYS}|{amount:g}"]["state"] == "done"


def test_precompute_failure_is_reported(client, monkeypatch):
    def boom(*a):
        raise RuntimeError("disk full")
    monkeypatch.setattr(api_mod, "_warm", boom)
    client.post("/api/v1/model-forecast/precompute", params=Q)
    job = api_mod._JOBS[f"retail|realiste|{N_DAYS}|{ui_state.BASE_REVENUE:g}"]
    assert job["state"] == "error" and "disk full" in job["message"]


# ── Résumé partagé + chat ──────────────────────────────────────────────────


def test_summary_is_honest_about_what_is_not_served(world, cache_dir):
    store = _build_cache(world)
    s = model_forecast_summary(store, 300)
    assert s["status"] == "COMPUTED_MODEL" and s["champion_model_family"] == "xgboost"
    h30 = s["horizons"]["30"]
    assert h30["next_days"]["mean_daily_p50"] == pytest.approx(np.mean([_weekly(o) for o in range(271, 301)]), abs=0.01)
    assert "NO model passes the quality gate" in s["llm_text"] and "simulated" in s["llm_text"]
    assert "never present a projection as a model forecast" in s["llm_text"]                 # consigne pour le LLM
    assert not any("Do not present" in l for l in s["summary_lines"])                         # ... mais pas dans le texte lu par l'utilisateur
    assert list(s["horizons"]) == ["30", "90", "180"]                                          # horizons en ordre croissant
    assert s["horizons"]["90"]["status"] == "NOT_SERVED" and s["horizons"]["180"]["status"] == "NOT_SERVED"
    early = model_forecast_summary(store, 100)                                  # avant le premier point de contrôle
    assert early["status"] == "NO_MODEL_FORECAST" and early["horizons"]["30"]["status"] == "WARMING_UP"


def _no_llm_cfg():
    return MultiAgentConfig(groq_api_key=None)


def _chat_state(summary, question="What will revenue look like?"):
    return {"messages": [], "user_question": question, "current_date": "2023-10-28",
            "daily_data": {"ca_history": [1000.0] * 70}, "model_forecast": summary,
            "risk_metrics": {"status": "OK", "risk_score": 0.2, "prob_stress_regime": 0.05, "current_ca": 1000.0, "ca_median_30d": 1000.0}}


def test_chat_offline_answer_contains_the_model_forecast(world, cache_dir):
    s = model_forecast_summary(_build_cache(world), 300)
    out = G.chat_node(_chat_state(s), _no_llm_cfg())["chat_response"]
    assert "xgboost" in out and "NO model passes the quality gate" in out


def test_chat_llm_receives_the_model_block_and_the_honesty_rules(world, cache_dir, monkeypatch):
    s = model_forecast_summary(_build_cache(world), 300)
    seen = {}

    class FakeLLM:
        def invoke(self, messages):
            seen["system"] = messages[0].content
            return types.SimpleNamespace(content="ok")

    monkeypatch.setattr(G, "_build_llm", lambda cfg: FakeLLM())
    G.chat_node(_chat_state(s), _no_llm_cfg())
    sys_txt = seen["system"]
    assert "[PREVISIONS_MODELE]" in sys_txt and "xgboost" in sys_txt and "NO model passes the quality gate" in sys_txt
    assert "PRIME sur" in sys_txt and "NOT_SERVED" in sys_txt                  # règles : priorité au modèle, honnêteté sur les horizons refusés
    assert "projection heuristique" in sys_txt                                    # l'ancienne projection est étiquetée comme telle


def test_chat_without_model_forecast_still_works(world):
    out = G.chat_node(_chat_state(None), _no_llm_cfg())["chat_response"]
    assert "Situation on" in out and "Model forecast" not in out


def test_model_alert_replaces_the_heuristic_one_and_works_in_replay_mode():
    served = {"horizons": {"30": {"status": "SERVED", "family": "xgboost", "next_days": {"vs_last_7d_pct": -15.0}}}}
    state = {"model_forecast": served, "daily_data": {"ca_history": [1000.0] * 70}}
    out = G.forecast_node(state, _no_llm_cfg())
    assert [a for a in out["alerts"] if a.startswith("FORECAST (modèle xgboost)")]
    replay = G.forecast_node({"model_forecast": served, "forecast_metrics": {"status": "COMPUTED_HEURISTIC", "horizons": {}}}, _no_llm_cfg())
    assert any("modèle xgboost" in a for a in replay["alerts"])
    fine = {"horizons": {"30": {"status": "SERVED", "family": "xgboost", "next_days": {"vs_last_7d_pct": 2.0}}}}
    assert not any("modèle" in a for a in G.forecast_node({"model_forecast": fine, "daily_data": {"ca_history": [1000.0] * 70}}, _no_llm_cfg()).get("alerts", []))

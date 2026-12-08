"""Tests des prévisions précalculées « comme au jour d » : points de contrôle, prédiction de chaque jour,
magasin avec travail en avance du curseur, métriques réalisées et courbe du dashboard."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from enterprise_features.base import FeatureInputs
from enterprise_features.build import build_all
from enterprise_forecasting import precompute as P
from enterprise_forecasting.store import ForecastStore
from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_ui.model_fan import build_model_fan
from simulation.stream_simulator import StreamSimulator

N_DAYS = 330


@pytest.fixture(scope="module")
def world():
    ds = generate(EnterpriseProfile(type_entreprise="retail", seed=42, horizon_simulation_jours=N_DAYS))
    sim = StreamSimulator(dataset_complet=ds, engine_postgres=None)
    fs = build_all(FeatureInputs.from_dataset(ds))
    return ds, sim, fs


def _wait(cond, timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.2)
    return False


def _tampered(fs, after: pd.Timestamp):
    d = fs.daily.copy()
    mask = pd.to_datetime(d["date"]) > after
    num = d.select_dtypes("number").columns
    d.loc[mask, num] = d.loc[mask, num] * 7 + 12345
    return type(fs)(daily=d, catalogue_summary=fs.catalogue_summary, clients_summary=fs.clients_summary,
                    geographie=fs.geographie, divergence_momentum_filiale=fs.divergence_momentum_filiale,
                    concentration_geographique=fs.concentration_geographique)


# ── Point-in-time ─────────────────────────────────────────────────────────


def test_non_point_in_time_feature_is_excluded():
    cols = P.point_in_time_columns()
    assert "encours_a_recevoir_30j" not in cols and len(cols) >= 20


def test_checkpoint_is_identical_with_truly_truncated_data(world):
    """Le point de contrôle calculé à partir des indicateurs DÉCOUPÉS au jour d doit être exactement celui
    calculé sur des données réellement tronquées à d : aucune information postérieure à d n'est utilisée."""
    _, sim, fs_full = world
    d = 280
    as_of = pd.Timestamp(sim.dates[d])
    fs_trunc = build_all(FeatureInputs.from_dataset(sim.tronquer_a(d)))
    a = P.train_checkpoint(fs_full, as_of, 30, "lightgbm")
    b = P.train_checkpoint(fs_trunc, as_of, 30, "lightgbm")
    assert a is not None and b is not None
    for k in P.QUANTILE_KEYS:
        assert a[k] == pytest.approx(b[k], rel=1e-9), k


def test_features_of_a_later_origin_equal_those_computed_on_data_truncated_at_that_day(world):
    """Un point de contrôle prédit aussi les jours SUIVANTS avec leurs propres indicateurs : ceux-ci doivent être
    identiques à ceux qu'on aurait calculés ce jour-là, avec des données tronquées à ce jour."""
    _, sim, fs_full = world
    cols = P.point_in_time_columns()
    full = fs_full.daily.copy(); full["date"] = pd.to_datetime(full["date"]).dt.normalize()
    for t in (285, 300):
        cut = pd.Timestamp(sim.dates[t]).normalize()
        trunc = build_all(FeatureInputs.from_dataset(sim.tronquer_a(t))).daily.copy()
        trunc["date"] = pd.to_datetime(trunc["date"]).dt.normalize()
        a = full.loc[full["date"] == cut, cols].astype(float).to_numpy()
        b = trunc.loc[trunc["date"] == cut, cols].astype(float).to_numpy()
        assert a.shape == b.shape == (1, len(cols))
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, err_msg=f"origine {t}")


def test_future_data_cannot_change_a_checkpoint(world):
    _, sim, fs_full = world
    as_of = pd.Timestamp(sim.dates[280])
    base = P.train_checkpoint(fs_full, as_of, 30, "lightgbm")
    again = P.train_checkpoint(_tampered(fs_full, as_of), as_of, 30, "lightgbm")
    for k in P.QUANTILE_KEYS:
        assert again[k] == pytest.approx(base[k], rel=1e-9), k


# ── Une prédiction par jour ────────────────────────────────────────────────


def test_checkpoint_predicts_every_day_it_covers(world):
    _, sim, fs = world
    d = 280
    rec = P.train_checkpoint(fs, pd.Timestamp(sim.dates[d]), 30, "lightgbm", n_origins=7)
    assert [o["date"] for o in rec["origins"]] == [str(pd.Timestamp(sim.dates[d + i]).date()) for i in range(7)]
    for o in rec["origins"]:
        q = [o[k] for k in P.QUANTILE_KEYS]
        assert q == sorted(q) and min(q) >= 0.0
    assert all(rec[k] == pytest.approx(rec["origins"][0][k]) for k in P.QUANTILE_KEYS)       # champs du jour as_of
    assert len({round(o["p50"], 6) for o in rec["origins"]}) > 1                              # pas une valeur recopiée


def test_a_days_prediction_cannot_depend_on_later_data(world):
    """La prédiction faite le jour t ne change pas si l'on falsifie ce qui arrive APRÈS t."""
    _, sim, fs = world
    d = 280
    as_of = pd.Timestamp(sim.dates[d])
    base = P.train_checkpoint(fs, as_of, 30, "lightgbm", n_origins=7)
    bad = P.train_checkpoint(_tampered(fs, pd.Timestamp(sim.dates[d + 3])), as_of, 30, "lightgbm", n_origins=7)
    for i in range(4):                                                    # origines d .. d+3
        for k in P.QUANTILE_KEYS:
            assert bad["origins"][i][k] == pytest.approx(base["origins"][i][k], rel=1e-9), (i, k)


def test_grid_respects_minimum_history_and_stride(world):
    _, _, fs = world
    for h in (30, 90, 180):
        grid = P.checkpoint_days(fs, h, N_DAYS, every=7)
        assert all(d % 7 == 0 and d >= P.min_checkpoint_day(fs, h) and d < N_DAYS for d in grid)
    assert P.min_checkpoint_day(fs, 180) > P.min_checkpoint_day(fs, 30)


def test_not_enough_history_returns_none(world):
    _, sim, fs = world
    assert P.train_checkpoint(fs, pd.Timestamp(sim.dates[100]), 90, "lightgbm") is None


# ── Magasin ────────────────────────────────────────────────────────────────


def test_store_stays_ahead_of_playhead_only_and_persists(world, tmp_path):
    _, sim, fs = world
    db = tmp_path / "f.sqlite"
    store = ForecastStore(fs, sim.dates, cache_path=db, horizons=(30,), lookahead=40, family_override={30: "lightgbm"})
    store.forced_stride = 14
    store.set_playhead(215)                                  # limite = 255
    store.start()
    grid = [d for d in store.grid(30) if d <= 255]
    assert grid
    assert _wait(lambda: all(d in store._points[30] for d in grid))
    time.sleep(1.0)
    assert max(store._points[30]) <= 255, "ne doit JAMAIS calculer au-delà de playhead + lookahead"
    store.stop()

    first = grid[0]
    rec = store._points[30][first]
    assert len(rec["origins"]) == 14                         # une prédiction par jour couvert

    roll = store.rolling(30, 240)                            # vu du jour 240
    assert max(roll) <= 240 + 30 and min(roll) == first + 30
    assert sorted(roll) == list(range(first + 30, 240 + 30 + 1)), "une valeur pour CHAQUE jour d'origine <= 240"
    assert roll[first + 30 + 3]["p50"] == pytest.approx(rec["origins"][3]["p50"])
    assert store.rolling(30, first - 1) == {}                # rien avant le premier point de contrôle

    reloaded = ForecastStore(fs, sim.dates, cache_path=db, horizons=(30,), lookahead=40, family_override={30: "lightgbm"})
    assert reloaded.rolling(30, 240)[first + 33]["p50"] == pytest.approx(roll[first + 33]["p50"])     # relu du disque
    assert reloaded.is_served(30)


def test_old_format_checkpoints_are_dropped_on_load(world, tmp_path):
    """Les points de contrôle de l'ancien format (sans prédiction quotidienne) sont recalculés ; le choix de famille est conservé."""
    import json, sqlite3
    _, sim, fs = world
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE selection(horizon INTEGER PRIMARY KEY, payload TEXT);"
                      "CREATE TABLE checkpoints(horizon INTEGER, day INTEGER, payload TEXT, PRIMARY KEY(horizon, day));")
    con.execute("INSERT INTO selection VALUES (30, ?)", (json.dumps({
        "passed_gate": True, "family": "lightgbm", "status": "SERVED", "gate_policy": P.gate_policy(30),
    }),))
    con.execute("INSERT INTO checkpoints VALUES (30, 252, ?)", (json.dumps({"p50": 1.0, "family": "lightgbm"}),))
    con.commit(); con.close()
    store = ForecastStore(fs, sim.dates, cache_path=db, horizons=(30,))
    assert store.is_served(30) and store._points[30] == {}


def test_horizon_that_fails_the_gate_is_never_computed(world):
    _, sim, fs = world
    store = ForecastStore(fs, sim.dates, horizons=(30, 90), lookahead=400)
    store._selection[30] = {"passed_gate": False, "family": "xgboost", "status": "GATE_FAILED_NOT_SERVED"}
    store._selection[90] = {"passed_gate": True, "family": "lightgbm", "status": "SERVED"}
    job = store._next_checkpoint_job()
    assert job is not None and job[0] == 90
    store._selection[90]["passed_gate"] = False
    assert store._next_checkpoint_job() is None
    assert store.status()["horizons"][30]["state"] == "gate_failed"


def test_cached_gate_decision_is_revalidated_and_old_family_points_are_discarded(world, tmp_path):
    import json

    _, sim, fs = world
    db = tmp_path / "stale-gate.sqlite"
    store = ForecastStore(fs, sim.dates, cache_path=db, horizons=(90,))
    comparison = {
        "lightgbm": {"mase": 0.568, "coverage": 0.872},
        "xgboost": {"mase": 0.566, "coverage": 0.846},
        "gradient_boosting": {"mase": 0.559, "coverage": 0.872},
    }
    stale = {
        "horizon": 90, "status": "SERVED", "family": "lightgbm", "passed_gate": True,
        "mase": 0.568, "coverage": 0.872, "comparison": comparison,
        "gate_policy": {"version": 0},
    }
    store._db.execute("INSERT INTO selection VALUES (?, ?)", (90, json.dumps(stale)))
    store._db.execute("INSERT INTO checkpoints VALUES (?, ?, ?)", (90, 300, json.dumps({"origins": []})))
    store._db.commit()

    store._load_from_disk()

    selection = store._selection[90]
    assert selection["passed_gate"] and selection["family"] == "gradient_boosting"
    assert selection["gate_policy"] == P.gate_policy(90)
    assert store._db.execute("SELECT COUNT(*) FROM checkpoints WHERE horizon = 90").fetchone()[0] == 0


def test_cached_selection_without_cv_metrics_is_insufficient_not_gate_failed():
    stale = {
        "horizon": 270, "status": "GATE_FAILED_NOT_SERVED", "family": "lightgbm", "passed_gate": False,
        "comparison": {
            "lightgbm": {"mase": None, "coverage": None},
            "xgboost": {"mase": None, "coverage": None},
        },
    }

    refreshed = P.revalidate_cached_selection(stale, 270)

    assert refreshed["status"] == "INSUFFICIENT_DATA"
    assert refreshed["family"] is None and not refreshed["passed_gate"]


def test_270_day_horizon_needs_more_history_and_is_reported_when_data_is_too_short(world):
    _, sim, fs = world
    assert 270 in P.DASHBOARD_HORIZONS
    assert P.min_checkpoint_day(fs, 270) > P.min_checkpoint_day(fs, 180) > P.min_checkpoint_day(fs, 90)
    assert P.min_checkpoint_day(fs, 270) > N_DAYS - 1
    store = ForecastStore(fs, sim.dates, horizons=(270,))
    store.start()
    assert _wait(lambda: 270 in store._selection, timeout=30)
    store.stop()
    assert store._selection[270]["status"] == "INSUFFICIENT_DATA"
    assert store.status()["horizons"][270]["state"] == "insufficient" and not store.is_served(270)


# ── Données synthétiques : métriques réalisées et courbe ─────────────────────


def _synthetic_store(world, horizons=(30,)):
    _, sim, fs = world
    store = ForecastStore(fs, sim.dates, horizons=horizons)
    for h in horizons:
        store._selection[h] = {"passed_gate": True, "family": "lightgbm", "status": "SERVED"}
    return store


def _put_run(store, h, d, p50s, spread=200.0):
    """Point de contrôle au jour d dont les origines sont d, d+1, ... avec les médianes données."""
    origins = [{"date": str(store.dates[d + i].date()), "p05": max(m - spread, 0.0), "p10": max(m - 0.7 * spread, 0.0),
                "p25": max(m - 0.4 * spread, 0.0), "p50": m, "p75": m + 0.4 * spread, "p90": m + 0.7 * spread,
                "p95": m + spread} for i, m in enumerate(p50s)]
    store._points[h][d] = {"horizon": h, "family": "lightgbm", "as_of": origins[0]["date"], "origins": origins,
                           **{k: origins[0][k] for k in P.QUANTILE_KEYS}}
    store._sorted_days[h] = sorted(store._points[h])


def _weekly(i):                                   # médiane non linéaire : tendance + rythme hebdomadaire
    return 1000.0 + 3.0 * i + 150.0 * np.sin(2 * np.pi * i / 7)


def _fill(store, h, first, last):
    for d in range(first, last + 1, 7):
        _put_run(store, h, d, [_weekly(d + i) for i in range(min(7, last - d + 1))])


def test_realized_metrics_use_every_matured_day(world):
    store = _synthetic_store(world)
    _fill(store, 30, 210, 300)
    actual = 1000.0 + 60.0 * np.sin(np.arange(400) / 3.0)
    m = store.realized_metrics(30, 300, actual)
    assert m["n"] == 61 and m["n"] == len([o for o in range(210, 301) if o + 30 <= 300])      # un point PAR JOUR mûr
    assert m["coverage"] is not None and m["mase"] is not None and m["mase"] >= 0.0
    assert store.realized_metrics(30, 300, np.full(400, 1000.0))["mase"] is None               # CA constant : MASE non défini
    assert store.realized_metrics(30, 230, actual)["mase"] is None                              # trop peu de jours mûrs


def test_rolling_never_reads_beyond_the_current_day(world):
    store = _synthetic_store(world)
    _fill(store, 30, 210, 300)
    roll = store.rolling(30, 250)
    assert max(roll) == 250 + 30 and all(t - 30 <= 250 for t in roll)


def test_fan_gives_one_distinct_value_per_day_and_is_not_a_straight_line(world):
    store = _synthetic_store(world)
    _fill(store, 30, 266, 300)
    hist = (1000.0 + 50 * np.sin(np.arange(301))).tolist()
    fan = build_model_fan(store, 300, 30, hist)
    assert fan is not None and not fan["partial"] and len(fan["x"]) == 30
    p50 = np.asarray(fan["daily"]["p50"])
    expected = [_weekly(o) for o in range(271, 301)]                   # origines 271..300 -> jours 301..330
    np.testing.assert_allclose(p50, expected)                          # exactement les prédictions du modèle, sans interpolation
    assert np.ptp(np.diff(p50, 2)) > 1.0                               # courbe non linéaire (rythme hebdomadaire)
    d = fan["daily"]
    for i in range(30):
        assert d["p05"][i] <= d["p25"][i] <= d["p50"][i] <= d["p75"][i] <= d["p95"][i]
    c = fan["cum"]
    assert all(b >= a - 1e-9 for a, b in zip(c["p50"], c["p50"][1:])) and c["p50"][-1] == pytest.approx(p50.sum())
    s = fan["sigma_cum"]
    for i in range(30):
        assert s["independent"][i] - 1e-9 <= s["used"][i] <= s["correlated"][i] + 1e-9
    assert fan["past"]["x"] == [t - 300 for t in range(296, 301)]      # passé : prédiction faite 30 j plus tôt
    assert fan["past"]["actual"] == [float(hist[t]) for t in range(296, 301)]


def test_fan_reports_partial_coverage_instead_of_pretending(world):
    store = _synthetic_store(world)
    _fill(store, 30, 266, 293)                                          # origines 266..293 : il manque 294..300 (7 jours)
    fan = build_model_fan(store, 300, 30, [1000.0] * 301)
    assert fan is not None and fan["partial"] and fan["covered"] == 30 - 7
    assert fan["first_full_day"] == 266 + 30 - 1


def test_fan_is_none_without_a_served_model_or_prediction(world):
    store = _synthetic_store(world)
    assert build_model_fan(store, 300, 30, [1000.0] * 301) is None      # aucune prédiction
    _fill(store, 30, 266, 300)
    store._selection[30]["passed_gate"] = False
    assert build_model_fan(store, 300, 30, [1000.0] * 301) is None      # porte non passée
    assert build_model_fan(None, 300, 30, [1000.0] * 301) is None


def test_after_a_jump_the_worker_serves_the_visible_window_first(world):
    """Après un saut en avant du curseur, on calcule d'abord ce que l'écran doit afficher (la fenêtre autour du curseur),
    pas les points les plus anciens."""
    _, sim, fs = world
    store = ForecastStore(fs, sim.dates, horizons=(30,), lookahead=150)
    store._selection[30] = {"passed_gate": True, "family": "lightgbm", "status": "SERVED"}
    store.forced_stride = 7
    store.set_playhead(320)
    first = store._next_checkpoint_job()
    assert first is not None and first[1] >= 320 - 30 - 7 + 2, first             # dans la fenêtre, pas le jour 210
    window = [d for d in store.grid(30) if 320 - 30 - 7 + 2 <= d <= 320]
    for d in window:
        store._points[30][d] = {"failed": True}
    nxt = store._next_checkpoint_job()
    assert nxt is not None and nxt[1] == store.grid(30)[0]                          # ensuite le reste, par jour croissant
    store.set_playhead(-1)                                                           # tout début : limite = jour 149 < premier point
    assert store._next_checkpoint_job() is None
    store.set_playhead(100)                                                          # lecture normale : ordre croissant inchangé
    assert store._next_checkpoint_job()[1] == store.grid(30)[0]


def test_the_horizon_being_viewed_is_selected_first(world):
    _, sim, fs = world
    store = ForecastStore(fs, sim.dates, horizons=(30, 60, 90))
    assert store._next_selection_horizon() == 30                                    # ordre par défaut : 30, 60, 90
    store.prioritize(90)
    assert store._next_selection_horizon() == 90
    store._selection[90] = {"passed_gate": False, "family": "xgboost", "status": "GATE_FAILED_NOT_SERVED"}
    assert store._next_selection_horizon() == 30                                    # déjà fait : on reprend l'ordre normal
    store.prioritize(999)                                                            # horizon inconnu : ignoré
    assert store._next_selection_horizon() == 30


def test_status_exposes_elapsed_time_and_an_estimate_from_finished_selections(world):
    _, sim, fs = world
    store = ForecastStore(fs, sim.dates, horizons=(30, 60, 90))
    store._selection[90] = {"passed_gate": False, "family": "xgboost", "status": "GATE_FAILED_NOT_SERVED"}
    store._selection_durations = [120.0]
    store._selecting, store._selecting_since = 30, time.time() - 45
    st = store.status()
    assert st["selecting"] == 30 and 44 <= st["selecting_elapsed"] <= 50
    assert st["avg_selection_seconds"] == pytest.approx(120.0) and st["remaining_horizons"] == 2

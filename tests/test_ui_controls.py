"""Régression : « Pause » ne stoppait pas la lecture. Un tick déjà en cours réécrivait l'état « en lecture »
après le clic (course entre callbacks). L'état de lecture est maintenant tenu côté serveur, sous verrou."""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["VERIS_SIM_DAYS"] = "90"
os.environ.setdefault(
    "VERIS_CACHE_DIR",
    str(Path(__file__).resolve().parents[1] / ".veris_cache" / "test_ui"),
)

import pytest

from enterprise_ui import app as ui
from enterprise_ui.state import ENGINE


class _Ctx:
    def __init__(self, trig):
        self.triggered_id = trig


@pytest.fixture(scope="module", autouse=True)
def ready():
    t0 = time.time()
    while ENGINE.status != "ready" and time.time() - t0 < 120:
        time.sleep(0.3)
    assert ENGINE.status == "ready"
    yield
    if ENGINE.forecasts is not None:
        ENGINE.forecasts.stop()


def _call(trig, store=None, jump=None):
    ui.ctx = _Ctx(trig)
    info = ENGINE.info()
    return ui.control_simulation(0, 0, 0, 0, info, jump, store)


def test_late_tick_cannot_restart_playback_after_pause():
    store, disabled, _j = _call("btn-reset")
    assert store["jour_courant"] == -1 and store["playing"] is False and disabled is True
    store, disabled, _j = _call("btn-play", store)
    assert store["playing"] is True and disabled is False and store["jour_courant"] == 0
    stale_store = dict(store)                                   # copie lue AVANT la pause, comme un callback en retard
    store, disabled, _j = _call("btn-pause", store)
    assert store["playing"] is False and disabled is True
    day_at_pause = ENGINE.jour

    late = _call("play-interval", stale_store)                  # le tick en retard croit encore « playing = True »
    assert late[0] is ui.no_update and late[1] is True          # ... mais le serveur dit « pause » : rien ne bouge
    assert ENGINE.jour == day_at_pause and ENGINE.playing is False


def test_play_advances_one_day_per_tick_then_stops_at_the_end():
    store, _, _j = _call("btn-reset")
    store, disabled, _j = _call("btn-play", store)
    for expected in range(1, 5):
        store, disabled, _j = _call("play-interval", store)
        assert store["jour_courant"] == expected and disabled is False
    ENGINE.jour = ENGINE.sim.n_dates - 2
    store, disabled, _j = _call("play-interval", store)
    assert store["jour_courant"] == ENGINE.sim.n_dates - 1 and store["playing"] is False and disabled is True


def test_play_after_the_end_restarts_from_the_beginning():
    ENGINE.jour, ENGINE.playing = ENGINE.sim.n_dates - 1, False
    store, disabled, _j = _call("btn-play", {})
    assert store["jour_courant"] == 0 and store["playing"] is True and disabled is False
    _call("btn-reset", store)


def test_reset_clears_everything():
    store, _, _j = _call("btn-reset")
    assert (store["jour_courant"], store["playing"]) == (-1, False)


def test_jump_goes_straight_to_a_day_and_keeps_the_play_state():
    store, _, _ = _call("btn-reset")
    store, disabled, reset_value = _call("jump-day", store, jump="40")
    assert store["jour_courant"] == 39 and store["playing"] is False and disabled is True
    assert reset_value == "0"                                    # le sélecteur est remis sur « Jump to… »
    _call("btn-play", store)
    store, disabled, _ = _call("jump-day", store, jump="60")
    assert store["jour_courant"] == 59 and store["playing"] is True and disabled is False   # la lecture continue après le saut
    _call("btn-pause", store)
    _call("btn-reset")


def test_jump_is_clamped_and_ignores_empty_values():
    _call("btn-reset")
    store, _, _ = _call("jump-day", {}, jump="99999")
    assert store["jour_courant"] == ENGINE.sim.n_dates - 1
    for empty in ("", "0", None):
        assert _call("jump-day", {}, jump=empty) == (ui.no_update, ui.no_update, ui.no_update)
    _call("btn-reset")


def test_badge_says_model_or_heuristic_and_why():
    fan = {"family": "xgboost"}
    assert ui._forecast_badge(None, fan, None, 30, 300)[1] == "v-badge model" and "xgboost" in ui._forecast_badge(None, fan, None, 30, 300)[0]
    assert "loading" in ui._forecast_badge(None, None, {"covered": 12}, 30, 300)[0]
    assert ui._forecast_badge(None, None, None, 30, 300)[0] == "HEURISTIC"

    class S:
        def __init__(self, state, first=None, error=None):
            self.st = {"horizons": {30: {"state": state, "first_day": first}, 90: {"state": "pending"}}, "error": error}
        def status(self):
            return self.st
    assert "selecting models" in ui._forecast_badge(S("selecting"), None, None, 30, 10)[0]
    assert "no model passes" in ui._forecast_badge(S("gate_failed"), None, None, 30, 10)[0]
    assert "model starts day 241" in ui._forecast_badge(S("serving", first=240), None, None, 30, 100)[0]
    assert "engine error" in ui._forecast_badge(S("serving", error="boom"), None, None, 30, 10)[0]


def test_badge_shows_elapsed_time_and_an_estimate_while_selecting():
    class S:
        def status(self):
            return {"horizons": {30: {"state": "serving"}, 60: {"state": "selecting"}, 90: {"state": "pending"}}, "error": None,
                    "selecting": 60, "selecting_elapsed": 130.0, "avg_selection_seconds": 200.0, "remaining_horizons": 2}
    text, cls, tip = ui._forecast_badge(S(), None, None, 60, 100)
    assert "+60 d · 2m10s" in text and "(1/3 done)" in text and cls == "v-badge wait"
    assert "Estimated time left: about 4m30s" in tip and "warmup" in tip                 # 200 s x 2 horizons - 130 s écoulées
    assert ui._fmt_dur(45) == "45s" and ui._fmt_dur(125) == "2m05s"


def _snap(n=30):
    base = [1000.0 + i for i in range(n)]
    snap = {"cum_p50": base, "history_values": [100.0, 240.0, 140.0]}
    for k in ("p05", "p25", "p50", "p75", "p95"):
        snap["cum_" + k] = base
        snap["forecast_" + k] = base
    return snap


def test_the_heuristic_curve_is_visibly_different_from_a_model_curve():
    """Le repli montre l'historique et reste visiblement étiqueté comme heuristique."""
    for view in ("daily", "cum"):
        fig = ui._forecast_fig(_snap(), 30, None, view)
        names = [t.name for t in fig.data]
        assert "Seasonal projection (heuristic)" in names and "Median (p50)" not in names
        line = [t for t in fig.data if t.name == "Seasonal projection (heuristic)"][0].line
        assert line.dash == "dash" and line.color != ui.C["teal"]
        assert any("not a trained model" in an.text for an in fig.layout.annotations)

    daily = [t for t in ui._forecast_fig(_snap(), 30, None, "daily").data if t.name == "Actual revenue"][0]
    assert list(daily.x) == [-2, -1, 0] and list(daily.y) == [100.0, 240.0, 140.0]

    fan = {"x": list(range(1, 31)), "past": {"x": [-1, 0], "actual": [1.0, 2.0], "daily": {k: [1.0, 2.0] for k in ("p05", "p25", "p50", "p75", "p95")}},
           "daily": {k: [1000.0 + i for i in range(30)] for k in ("p05", "p25", "p50", "p75", "p95")},
           "cum": {k: [1000.0 + i for i in range(30)] for k in ("p05", "p25", "p50", "p75", "p95")}}
    for view in ("daily", "cum"):
        fig = ui._forecast_fig(_snap(), 30, fan, view)
        names = [t.name for t in fig.data]
        assert "Median (p50)" in names and "Seasonal projection (heuristic)" not in names
        assert not any("not a trained model" in an.text for an in fig.layout.annotations)


def test_base_revenue_editor_opens_validates_and_closes(monkeypatch):
    monkeypatch.setattr(ui, "ctx", _Ctx("btn-edit-base-revenue"))
    opened = ui.edit_base_revenue(1, 0, 0, 85000)
    assert opened[1] == {"display": "inline-block"}
    assert opened[3] == {"display": "inline-flex"}

    monkeypatch.setattr(ui, "ctx", _Ctx("btn-apply-base-revenue"))
    invalid = ui.edit_base_revenue(1, 1, 0, 0)
    assert invalid[1] == {"display": "inline-block"}
    assert "positive number" in invalid[5]

    saved = ui.edit_base_revenue(1, 2, 0, 125000)
    assert saved[0] == {"display": "inline-block"}
    assert saved[1] == {"display": "none"}
    assert saved[-1] == 125000.0

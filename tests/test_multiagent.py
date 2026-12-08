from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from enterprise_multiagent import MultiAgentConfig, VerisAgentState, build_veris_graph, VerisMultiAgentGraph
from enterprise_multiagent.config import MultiAgentConfig as _CfgAlias
from enterprise_multiagent.graph import (
    _should_run_forecast,
    chat_node,
    forecast_node,
    monitor_node,
    orchestrator_node,
    risk_node,
)
from enterprise_multiagent.state import VerisAgentState as _StateAlias


# ── Fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def cfg_no_llm():
    """Configuration de test : pas de clé Groq → mode heuristique fallback.
    Évite tout appel réseau dans les tests CI."""
    return MultiAgentConfig(
        groq_api_key=None,
        default_model="llama-3.1-8b-instant",
        risk_forecast_threshold=0.60,
    )


@pytest.fixture
def cfg_with_fake_key():
    """Configuration avec une fausse clé — utile pour vérifier que le
    code qui valide `has_groq_key` fonctionne, SANS déclencher de réel
    appel (ChatGroq plante si la clé est invalide, ce que les tests
    d'intégration évitent en patchant ChatGroq)."""
    return MultiAgentConfig(groq_api_key="gsk_fake_test_key_12345")


@pytest.fixture
def sample_ca_history():
    """Série CA plausible : 90 jours, saisonnalité hebdomadaire, tendance
    légère à la baisse sur la fin (pour produire un risk_score décent
    sans être complètement aléatoire)."""
    rng = np.random.default_rng(42)
    base = 3000.0
    t = np.arange(90)
    weekly = 500 * np.sin(2 * np.pi * t / 7)
    trend = -2 * t
    noise = rng.normal(0, 150, size=90)
    ca = np.maximum(500.0, base + weekly + trend + noise)
    return ca.tolist()


@pytest.fixture
def tick_result():
    """Retour typique d'un StreamSimulator.tick() — comme produit par
    simulation/stream_simulator.py:284."""
    return {
        "jour_index": 42,
        "date": "2026-04-15",
        "insere_par_table": {
            "commande": 12,
            "ligne_commande": 31,
            "facture": 11,
            "paiement": 10,
            "dim_client": 3,
        },
        "total_insere": 67,
    }


# ══════════════════════════════ #1. Config & State ════════════════════


def test_config_env_key_reading(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env_abc")
    cfg = MultiAgentConfig()
    assert cfg.groq_api_key == "gsk_from_env_abc"
    assert cfg.has_groq_key is True


def test_config_defaults_without_env(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    cfg = MultiAgentConfig()
    assert cfg.has_groq_key is False
    assert cfg.default_model == "qwen/qwen3.8-27b"
    assert cfg.model(prefer_fallback=False) == "qwen/qwen3.8-27b"
    assert cfg.model(prefer_fallback=True) == "allam-2-7b"


def test_state_typeddict_accepts_partial():
    """VerisAgentState est total=False : on peut construire un state
    avec seulement 2-3 clés sans KeyError."""
    s: VerisAgentState = {
        "current_date": "2026-01-01",
        "messages": [],
    }
    assert s["current_date"] == "2026-01-01"
    assert "risk_metrics" not in s


def test_state_all_fields_allowed():
    s: VerisAgentState = {
        "messages": [HumanMessage(content="ok"), AIMessage(content="ok")],
        "current_date": "2026-04-15",
        "daily_data": {"tick": {}},
        "risk_metrics": {"status": "OK"},
        "forecast_metrics": {"status": "OK"},
        "alerts": ["alerte"],
        "final_report": "rapport",
        "risk_summary": "summary",
        "user_question": "question",
        "chat_response": "reponse",
    }
    assert len(s) == 10


# ══════════════════════════════ #2. Nœuds isolés ══════════════════════


def test_monitor_node_ingests_tick(cfg_no_llm, tick_result):
    out = monitor_node({}, cfg_no_llm, simulator_tick_result=tick_result)
    assert out["current_date"] == "2026-04-15"
    assert out["daily_data"]["jour_index"] == 42
    assert out["daily_data"]["total_insere"] == 67
    assert out["daily_data"]["new_rows_breakdown"]["total_rows"] == 67
    assert out["alerts"] == []


def test_monitor_node_zero_rows_alerts(cfg_no_llm):
    empty_tick = {"jour_index": 3, "date": "2026-01-04",
                  "insere_par_table": {}, "total_insere": 0}
    out = monitor_node({}, cfg_no_llm, simulator_tick_result=empty_tick)
    assert len(out["alerts"]) >= 1
    assert any("aucune transaction" in a for a in out["alerts"])


def test_risk_node_computes_metrics(cfg_no_llm, sample_ca_history):
    state = {"daily_data": {"ca_history": sample_ca_history}}
    out = risk_node(state, cfg_no_llm)
    metrics = out["risk_metrics"]
    assert metrics["status"] == "OK"
    assert 0.0 <= metrics["risk_score"] <= 1.0
    assert "prob_stress_regime" in metrics
    assert isinstance(out["risk_summary"], str) and len(out["risk_summary"]) > 10


def test_risk_node_no_history_graceful(cfg_no_llm):
    out = risk_node({}, cfg_no_llm)
    assert out["risk_metrics"]["status"] == "NO_CA_HISTORY"
    assert out["risk_metrics"]["risk_score"] == 0.0


def test_risk_node_high_score_triggers_alert(cfg_no_llm, sample_ca_history):
    state = {
        "daily_data": {"ca_history": sample_ca_history},
        "risk_metrics": {
            "status": "OK",
            "risk_score": 0.92,
            "prob_stress_regime": 0.82,
            "max_drawdown_historic": -0.18,
            "current_ca": 1500,
            "ca_median_30d": 3000,
        },
    }
    out = risk_node(state, cfg_no_llm)
    assert any("ALERTE RISQUE" in a for a in out["alerts"])
    assert any("STRESS" in a for a in out["alerts"])


def test_should_run_forecast_routing(cfg_no_llm):
    low = {"risk_metrics": {"risk_score": 0.10}}
    high = {"risk_metrics": {"risk_score": 0.85}}
    missing: VerisAgentState = {}
    assert _should_run_forecast(low, cfg_no_llm) == "orchestrator_node"
    assert _should_run_forecast(high, cfg_no_llm) == "forecast_node"
    assert _should_run_forecast(missing, cfg_no_llm) == "orchestrator_node"


def test_forecast_node_skips_when_no_history(cfg_no_llm):
    out = forecast_node({}, cfg_no_llm)
    assert out["forecast_metrics"]["status"] == "SKIPPED_NO_DATA"


def test_forecast_node_computes_horizons(cfg_no_llm, sample_ca_history):
    state = {"daily_data": {"ca_history": sample_ca_history}}
    out = forecast_node(state, cfg_no_llm)
    fm = out["forecast_metrics"]
    assert fm["status"] == "COMPUTED_HEURISTIC"
    for h in ("30", "60", "90"):
        assert h in fm["horizons"]
        horizon = fm["horizons"][h]
        assert horizon["p10"] <= horizon["p50"] <= horizon["p90"]


def test_orchestrator_node_produces_report(cfg_no_llm, tick_result, sample_ca_history):
    state: VerisAgentState = {}
    state.update(monitor_node(state, cfg_no_llm, simulator_tick_result=tick_result))
    state["daily_data"]["ca_history"] = sample_ca_history
    state.update(risk_node(state, cfg_no_llm))
    state.update(forecast_node(state, cfg_no_llm))
    out = orchestrator_node(state, cfg_no_llm)
    assert isinstance(out["final_report"], str) and len(out["final_report"]) > 40


def test_chat_node_without_llm(cfg_no_llm):
    state: VerisAgentState = {
        "current_date": "2026-04-15",
        "final_report": "=== RAPPORT OK ===",
        "risk_summary": "risque faible",
        "alerts": ["pas d'alerte"],
        "user_question": "Quel est le risque aujourd'hui ?",
        "messages": [],
    }
    out = chat_node(state, cfg_no_llm)
    assert isinstance(out["chat_response"], str)
    assert len(out["chat_response"]) > 0
    assert len(out["messages"]) == 2  # Human + AI ajoutés


# ════════════════════════════ #3. Graphe LangGraph ════════════════════


def test_graph_compiles(cfg_no_llm):
    graph = build_veris_graph(cfg_no_llm)
    if graph is None:
        pytest.skip("langgraph non disponible, fallback hors-graphe testé ailleurs")
    assert graph is not None
    assert hasattr(graph, "invoke")


def test_wrapper_veris_multi_agent_graph(cfg_no_llm, tick_result, sample_ca_history):
    wrapper = VerisMultiAgentGraph(cfg_no_llm)
    assert wrapper.config is cfg_no_llm
    initial: VerisAgentState = {"daily_data": {"ca_history": sample_ca_history}}
    result = wrapper.invoke(
        initial,
        simulator_tick_result=tick_result,
        run_chat=True,
        user_question="Résumez-moi la situation.",
    )
    assert "final_report" in result
    assert "risk_metrics" in result
    assert result["current_date"] == "2026-04-15"
    assert "chat_response" in result


def test_graph_end_to_end_risk_high_takes_forecast_branch(cfg_no_llm, sample_ca_history, tick_result):
    """Force un risk_score élevé pour vérifier que la branche forecast
    est bien empruntée (forecast_metrics.status != SKIPPED_NO_DATA)."""
    wrapper = VerisMultiAgentGraph(cfg_no_llm)
    initial: VerisAgentState = {
        "daily_data": {"ca_history": sample_ca_history},
        "risk_metrics": {
            "status": "OK",
            "risk_score": 0.90,
            "prob_stress_regime": 0.70,
            "max_drawdown_historic": -0.12,
            "current_ca": 2000,
            "ca_median_30d": 2600,
        },
    }
    result = wrapper.invoke(initial, simulator_tick_result=tick_result)
    fm = result.get("forecast_metrics") or {}
    assert fm.get("status") in ("COMPUTED_HEURISTIC",)
    assert result.get("final_report") is not None


def test_graph_end_to_end_risk_low_skips_forecast(cfg_no_llm, sample_ca_history, tick_result):
    wrapper = VerisMultiAgentGraph(cfg_no_llm)
    initial: VerisAgentState = {
        "daily_data": {"ca_history": sample_ca_history},
        "risk_metrics": {
            "status": "OK",
            "risk_score": 0.10,
            "prob_stress_regime": 0.05,
            "max_drawdown_historic": -0.01,
            "current_ca": 3200,
            "ca_median_30d": 3100,
        },
    }
    result = wrapper.invoke(initial, simulator_tick_result=tick_result)
    fm = result.get("forecast_metrics") or {}
    assert fm.get("status") == "SKIPPED_NO_DATA" or "horizons" not in fm


# ══════════════════ #4. Intégration : package public API ═════════════


def test_package_imports_are_public():
    """__all__ dans __init__.py doit exposer les 4 symboles promis."""
    import enterprise_multiagent as ema
    for name in ("MultiAgentConfig", "VerisAgentState",
                 "build_veris_graph", "VerisMultiAgentGraph"):
        assert hasattr(ema, name), f"enterprise_multiagent.{name} manquant"


def test_all_new_files_have_future_annotations():
    """Vérification d'hygiène : TOUS les nouveaux fichiers .py du
    package enterprise_multiagent ont bien from __future__ import annotations
    en première ligne non vide."""
    from pathlib import Path
    pkg = Path(__file__).resolve().parent.parent / "enterprise_multiagent"
    files = ["__init__.py", "config.py", "state.py", "graph.py"]
    for fname in files:
        fpath = pkg / fname
        lines = [ln.strip() for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert lines and lines[0] == "from __future__ import annotations", (
            f"{fname} manque 'from __future__ import annotations' : 1ere ligne = {lines[0] if lines else '(vide)'}"
        )

from __future__ import annotations

from typing import Any, Dict, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from enterprise_multiagent.config import MultiAgentConfig
from enterprise_multiagent.state import VerisAgentState
from enterprise_risk.engine import normalize_revenue_risk

try:
    from langchain_groq import ChatGroq
    _GROQ_AVAILABLE = True
except ImportError:
    _GROQ_AVAILABLE = False

try:
    from langgraph.graph import END, START, StateGraph
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"


RISK_LEVEL_THRESHOLD = 0.60


def _build_llm(config: MultiAgentConfig, prefer_fallback: bool = False):
    """Construit l'instance ChatGroq si la clé est dispo, sinon None.

    Retourne None en mode 'no-LLM' pour que les nœuds tombent sur un
    résumé textuel heuristique (garantit que le graphe s'exécute même
    sans GROQ_API_KEY — essentiel pour les tests CI hors-ligne)."""
    if not _GROQ_AVAILABLE or not config.has_groq_key:
        return None
    return ChatGroq(
        groq_api_key=config.groq_api_key,
        model_name=config.model(prefer_fallback=prefer_fallback),
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )


def llm_unavailable_reason(config: MultiAgentConfig) -> Optional[str]:
    """Pourquoi le LLM ne peut pas être construit (None s'il peut l'être). Rend visibles les échecs silencieux."""
    if not _GROQ_AVAILABLE:
        return "the langchain-groq package is not installed (pip install langchain-groq)"
    if not config.has_groq_key:
        return "no GROQ_API_KEY found (check the .env file at the project root)"
    return None


def _call_llm_or_fallback(llm, prompt: str, fallback_text: str) -> str:
    """Appelle le LLM si disponible, sinon retourne le fallback.

    Isolé dans une helper pour que chaque nœud ne duplique pas la
    logique de try/except ni la vérification None."""
    if llm is None:
        return fallback_text
    try:
        messages: list[BaseMessage] = [HumanMessage(content=prompt)]
        response = llm.invoke(messages)
        content = getattr(response, "content", None)
        if isinstance(content, str):
            return content
        return str(content) if content is not None else fallback_text
    except Exception:
        return fallback_text


# ═══════════════════════════════════════════════════════════════════════
# Nœuds du graphe
# ═══════════════════════════════════════════════════════════════════════


def monitor_node(state: VerisAgentState, config: MultiAgentConfig,
                  simulator_tick_result: Optional[Dict[str, Any]] = None) -> VerisAgentState:
    """Nœud #1 — Monitor : extrait les données du tick StreamSimulator.

    Peut être appelé :
      - avec un `simulator_tick_result` déjà fourni par l'appelant
        (mode 'batch orchestrated' : le superviseur a déjà tické) ;
      - ou avec un `daily_data` présent dans state (mode 'replay' ou
        tests unitaires).

    Produit : current_date + daily_data normalisés."""
    existing_daily = state.get("daily_data") or {}
    tick = simulator_tick_result if simulator_tick_result is not None else existing_daily.get("tick")

    current_date = state.get("current_date")
    if tick and isinstance(tick, dict):
        if "date" in tick and not current_date:
            current_date = tick["date"]

    daily_data = dict(existing_daily)
    if tick and isinstance(tick, dict):
        daily_data["tick"] = tick
        daily_data["jour_index"] = tick.get("jour_index")
        daily_data["total_insere"] = tick.get("total_insere")
        daily_data["insere_par_table"] = tick.get("insere_par_table", {})

    if "new_rows_breakdown" not in daily_data:
        insere_par_table = daily_data.get("insere_par_table") or {}
        total = sum(int(v) for v in insere_par_table.values() if isinstance(v, int))
        daily_data["new_rows_breakdown"] = {
            "by_table": insere_par_table,
            "total_rows": total,
        }

    new_alerts: list[str] = list(state.get("alerts") or [])
    if daily_data.get("total_insere") == 0 and daily_data.get("jour_index") is not None:
        new_alerts.append(
            f"Jour {daily_data['jour_index']} ({current_date or '?'}) : aucune transaction insérée — anomalie possible."
        )

    return {
        "current_date": current_date or state.get("current_date") or "",
        "daily_data": daily_data,
        "alerts": new_alerts,
    }


def risk_node(state: VerisAgentState, config: MultiAgentConfig) -> VerisAgentState:
    """Nœud #2 — Risk : exécute enterprise_risk puis demande un résumé
    exécutif au LLM.

    Si `risk_metrics` est déjà fourni dans state (tests ou mode replay),
    on ne recalcule pas — le graphe est alors purement décisionnel."""
    risk_metrics = state.get("risk_metrics") or {}

    if not risk_metrics:
        ca_history = (state.get("daily_data") or {}).get("ca_history")
        if ca_history is not None:
            try:
                import numpy as np
                arr = np.asarray(ca_history, dtype=float)
                if len(arr) >= 30:
                    last_val = float(arr[-1])
                    max_val = float(arr.max())
                    drawdown_current = (last_val - max_val) / max_val if max_val > 0 else 0.0
                    recent = arr[-30:]
                    p50 = float(np.percentile(recent, 50))
                    p05 = float(np.percentile(recent, 5))
                    # Voir enterprise_ui/sim_bridge.py::compute_risk_metrics :
                    # moyenne lissée 7j plutôt que le dernier jour brut, pour
                    # éviter la saturation à 1.0 sur les profils à faible
                    # volume (SaaS/Services/Industrie) où des jours à CA nul
                    # sont fréquents par intermittence normale.
                    recent_lisse = arr[-7:] if len(arr) >= 7 else arr
                    valeur_courante_lissee = float(recent_lisse.mean())
                    risk_score, current_regime_prob_stress = normalize_revenue_risk(valeur_courante_lissee, p50)
                    risk_metrics = {
                        "status": "OK",
                        "n_days": len(arr),
                        "current_ca": last_val,
                        "ca_median_30d": p50,
                        "var_95_30d": p05,
                        "es_95_30d": float(np.percentile(arr[arr <= p05], 50)) if (arr <= p05).any() else p05,
                        "max_drawdown_historic": drawdown_current,
                        "prob_stress_regime": current_regime_prob_stress,
                        "risk_score": risk_score,
                        "scenarios": {"base": {"p10": [], "p50": [], "p90": []}},
                    }
            except Exception:
                risk_metrics = {"status": "COMPUTE_ERROR"}
        else:
            risk_metrics = {"status": "NO_CA_HISTORY", "risk_score": 0.0}

    risk_score = float(risk_metrics.get("risk_score", 0.0))
    regime = risk_metrics.get("prob_stress_regime", 0.0)
    drawdown = risk_metrics.get("max_drawdown_historic", 0.0)
    ca_current = risk_metrics.get("current_ca")
    ca_median = risk_metrics.get("ca_median_30d")

    heuristic_summary = (
        f"Synthèse risques — score={risk_score:.2f} | "
        f"régime_stress_P={regime:.2f} | drawdown_max={drawdown:.3f} | "
        f"CA_courant={ca_current} vs médiane_30j={ca_median}. "
    )
    if risk_score >= config.risk_forecast_threshold:
        heuristic_summary += "NIVEAU ÉLEVÉ : déclenchement prévisions forecast."
    else:
        heuristic_summary += "Risque maîtrisé : prévisions forecast facultatives."

    llm = _build_llm(config)
    llm_prompt = (
        "Rédige un résumé exécutif de 2-3 phrases en français sur les risques "
        "entreprise détectés aujourd'hui, à partir de ces métriques :\n"
        f"- risk_score (0..1, 1=le pire) : {risk_score:.3f}\n"
        f"- prob. régime 'stress' : {regime:.2%}\n"
        f"- drawdown historique : {drawdown:.3%}\n"
        f"- CA courant vs médiane 30j : {ca_current} / {ca_median}\n"
        f"Réponds UNIQUEMENT avec le texte, aucune mise en forme."
    )
    final_summary = _call_llm_or_fallback(llm, llm_prompt, heuristic_summary)

    alerts = list(state.get("alerts") or [])
    if risk_score >= config.risk_forecast_threshold:
        alerts.append(
            f"ALERTE RISQUE : score={risk_score:.2f} dépasse le seuil {config.risk_forecast_threshold:.2f}."
        )
    if float(risk_metrics.get("prob_stress_regime", 0.0)) >= 0.75:
        alerts.append("Régime macro STRESS détecté avec haute confiance.")

    return {
        "risk_metrics": risk_metrics,
        "risk_summary": final_summary,
        "alerts": alerts,
    }


def _should_run_forecast(state: VerisAgentState, config: MultiAgentConfig) -> str:
    """Condition de routage : 'forecast_node' si risque élevé, sinon 'orchestrator_node'."""
    risk_metrics = state.get("risk_metrics") or {}
    score = float(risk_metrics.get("risk_score", 0.0))
    return "forecast_node" if score >= config.risk_forecast_threshold else "orchestrator_node"


def _model_forecast_alert(state: VerisAgentState) -> Optional[str]:
    """Alerte fondée sur la prévision d'un MODÈLE ENTRAÎNÉ à +30 j (None s'il n'est pas servi ou si rien d'inquiétant)."""
    h30 = ((state.get("model_forecast") or {}).get("horizons") or {}).get("30") or {}
    if h30.get("status") != "SERVED":
        return None
    pct = (h30.get("next_days") or {}).get("vs_last_7d_pct")
    if pct is not None and pct <= -10.0:
        return (f"FORECAST (modèle {h30.get('family')}) : baisse attendue sur 30j "
                f"({pct:+.1f}% vs la moyenne des 7 derniers jours).")
    return None


def forecast_node(state: VerisAgentState, config: MultiAgentConfig) -> VerisAgentState:
    """Nœud #3 — Forecast : lance les prévisions 30/60/90j si le risque
    le justifie (seuil MultiAgentConfig.risk_forecast_threshold).

    En mode 'state replay' les forecast_metrics existent déjà : on ne
    rejoue pas le coût d'entraînement des modèles."""
    existing = state.get("forecast_metrics")
    if existing:
        out: VerisAgentState = {"forecast_metrics": existing}
        model_alert = _model_forecast_alert(state)
        if model_alert:                                   # même alerte en mode rejeu
            out["alerts"] = list(state.get("alerts") or []) + [model_alert]
        return out

    risk_metrics = state.get("risk_metrics") or {}
    ca_history = (state.get("daily_data") or {}).get("ca_history")

    forecast_metrics: Dict[str, Any] = {"status": "SKIPPED_NO_DATA"}
    if ca_history is not None:
        try:
            import numpy as np
            arr = np.asarray(ca_history, dtype=float)
            if len(arr) >= 60:
                last = float(arr[-1])
                trend = float(np.polyfit(np.arange(len(arr)), arr, 1)[0])
                signal_to_noise = float(np.mean(np.abs(np.diff(arr[-30:]))) / (float(np.std(arr[-30:])) + 1e-9))
                horizons = {}
                for h in (30, 60, 90):
                    delta = trend * h
                    naive_med = float(np.median(arr[-30:]))
                    p10 = (naive_med + delta) * 0.90
                    p50 = naive_med + delta
                    p90 = (naive_med + delta) * 1.10
                    horizons[str(h)] = {"p10": p10, "p50": p50, "p90": p90}
                forecast_metrics = {
                    "status": "COMPUTED_HEURISTIC",
                    "n_training_points": len(arr),
                    "last_ca": last,
                    "daily_trend": trend,
                    "signal_to_noise": signal_to_noise,
                    "horizons": horizons,
                    "champion_model_family": "heuristic_naive_trend",
                }
        except Exception:
            forecast_metrics = {"status": "COMPUTE_ERROR"}

    alerts = list(state.get("alerts") or [])
    # Prévision d'un modèle entraîné (fournie par l'UI / l'API) : elle PRIME sur l'heuristique pour l'alerte à 30 j.
    model_serves_30 = (((state.get("model_forecast") or {}).get("horizons") or {}).get("30") or {}).get("status") == "SERVED"
    model_alert = _model_forecast_alert(state)
    if model_alert:
        alerts.append(model_alert)
    if (not model_serves_30 and isinstance(forecast_metrics, dict)
            and forecast_metrics.get("status") == "COMPUTED_HEURISTIC"):
        horizons = forecast_metrics.get("horizons") or {}
        h30 = horizons.get("30")
        if h30 and (h30.get("p50", 0) < forecast_metrics.get("last_ca", 0) * 0.90):
            alerts.append(
                f"FORECAST : baisse attendue sur 30j (P50 ≈ {h30['p50']:.0f} vs dernier CA {forecast_metrics['last_ca']:.0f})."
            )

    return {"forecast_metrics": forecast_metrics, "alerts": alerts}


def orchestrator_node(state: VerisAgentState, config: MultiAgentConfig) -> VerisAgentState:
    """Nœud #4 — Orchestrateur : synthèse finale via Groq LLM.

    Agrège daily_data, risk_summary, forecast_metrics et alerts pour
    produire un rapport exécutif unique destiné au Chatbot / dashboard."""
    date_label = state.get("current_date") or "date inconnue"
    risk_summary = state.get("risk_summary") or "(pas de synthèse risques)"
    model_block = (state.get("model_forecast") or {}).get("llm_text") or "(aucune prévision de modèle disponible)"
    risk_metrics = state.get("risk_metrics") or {}
    forecast_metrics = state.get("forecast_metrics") or {}
    alerts = state.get("alerts") or []
    daily_data = state.get("daily_data") or {}
    breakdown = daily_data.get("new_rows_breakdown") or {}
    total_rows = breakdown.get("total_rows", 0)

    heuristic_report = (
        f"=== RAPPORT EXÉCUTIF VERIS — {date_label} ===\n"
        f"Volume de données : {total_rows} nouvelles lignes insérées.\n"
        f"Risques : {risk_summary}\n"
        f"Forecast : statut={forecast_metrics.get('status', '—')}, "
        f"famille_modèle={forecast_metrics.get('champion_model_family', '—')}.\n"
    )
    model_lines = (state.get("model_forecast") or {}).get("summary_lines") or []
    if model_lines:
        heuristic_report += "Prévisions des modèles entraînés :\n  - " + "\n  - ".join(model_lines) + "\n"
    if alerts:
        heuristic_report += f"Alertes ({len(alerts)}) :\n  - " + "\n  - ".join(alerts) + "\n"
    else:
        heuristic_report += "Aucune alerte active.\n"
    heuristic_report += "Recommandation : poursuivre la surveillance quotidienne."

    llm = _build_llm(config)
    llm_prompt = (
        f"Rédige un rapport exécutif VERIS pour le {date_label}.\n"
        f"Données du jour : {total_rows} lignes insérées.\n"
        f"Synthèse risques : {risk_summary}\n"
        f"Métriques risques brutes : {risk_metrics}\n"
        f"Résultats forecast (projection heuristique) : {forecast_metrics}\n"
        f"Prévisions des modèles entraînés :\n{model_block}\n"
        f"Liste des alertes : {alerts}\n"
        "Structure en 3 paragraphes : Situation / Risques / Actions recommandées. "
        "Réponds UNIQUEMENT le texte, en français."
    )
    final_report = _call_llm_or_fallback(llm, llm_prompt, heuristic_report)

    return {"final_report": final_report}


def _offline_chat_summary(state: VerisAgentState, n_blocks: int) -> str:
    """Réponse de repli (sans LLM) : un vrai résumé chiffré de l'état courant,
    plutôt qu'un message technique. Utilisé si aucune clé API n'est
    configurée ou si l'appel au LLM échoue."""
    rm = state.get("risk_metrics") or {}
    date = state.get("current_date") or "N/A"
    lines: list[str] = []
    if rm.get("status") == "OK":
        score = float(rm.get("risk_score", 0.0))
        side = "above" if score >= RISK_LEVEL_THRESHOLD else "below"
        lines.append(f"- Risk score **{score:.2f}**, {side} the {RISK_LEVEL_THRESHOLD:.2f} alert threshold")
        lines.append(f"- Probability of a stress regime: **{float(rm.get('prob_stress_regime', 0.0)) * 100:.1f}%**")
        lines.append(f"- Latest daily revenue **{float(rm.get('current_ca', 0.0)):,.0f}** vs. 30-day median "
                     f"**{float(rm.get('ca_median_30d', 0.0)):,.0f}**")
    else:
        lines.append("- Not enough revenue history yet — start the simulation to get risk metrics.")
    for model_line in (state.get("model_forecast") or {}).get("summary_lines") or []:
        lines.append(f"- Model forecast {model_line}")
    alerts = state.get("alerts") or []
    lines.append(f"- Active alerts: **{len(alerts)}**" + ("" if not alerts else " — " + "; ".join(str(a) for a in alerts[:3])))
    return (f"**Situation on {date}**\n\n" + "\n".join(lines) +
            "\n\n_Local mode: no LLM is connected, so this is a summary of the current metrics "
            "rather than an answer to your exact question._")


def chat_node(state: VerisAgentState, config: MultiAgentConfig) -> VerisAgentState:
    """Nœud #5 — Chat : Q&R conversationnel sur l'état du projet.

    Lit `messages` (historique) et `user_question` (dernière question),
    injecte dans le system prompt le résumé exécutif + risk_summary +
    forecast_metrics + alerts pour que ChatGroq réponde en connaissance
    de cause."""
    messages = list(state.get("messages") or [])
    user_question = state.get("user_question") or ""

    context_chunks = []
    if state.get("final_report"):
        context_chunks.append(f"[RAPPORT_EXECUTIF]\n{state['final_report']}")
    if state.get("risk_summary"):
        context_chunks.append(f"[RISQUES_SUMMARY]\n{state['risk_summary']}")
    mf = state.get("model_forecast") or {}
    if mf.get("llm_text"):
        context_chunks.append(f"[PREVISIONS_MODELE]\n{mf['llm_text']}")
    fm = state.get("forecast_metrics") or {}
    if fm and fm.get("status") != "SKIPPED_NO_DATA":
        context_chunks.append(f"[FORECAST_METRICS] (projection heuristique : tendance linéaire, PAS un modèle entraîné)\n{fm}")
    if state.get("alerts"):
        context_chunks.append("[ALERTES_ACTIVES]\n" + "\n".join(f"- {a}" for a in state["alerts"]))
    if state.get("current_date"):
        context_chunks.append(f"[DATE_SIMULATION]\n{state['current_date']}")

    system_text = (
        "Tu es VERIS Assistant, l'assistant exécutif de la plateforme "
        "Enterprise Risk & Forecasting. Réponds dans la langue de la question de l'utilisateur, concis, "
        "factuel, en te basant UNIQUEMENT sur le contexte fourni ci-dessous. "
        "Si l'information n'est pas dans le contexte, dis-le explicitement.\n"
        "Règles sur les prévisions : le bloc PREVISIONS_MODELE contient les prévisions des modèles entraînés et PRIME sur "
        "FORECAST_METRICS (simple tendance linéaire). Cite toujours la famille du modèle, l'horizon et les métriques "
        "RÉALISÉES quand elles existent. Si un horizon est « NOT_SERVED » ou « PARTIAL », dis-le et n'invente aucune prévision "
        "de modèle pour cet horizon : présente au besoin la projection heuristique en la nommant comme telle. Rappelle que "
        "la valeur d'un jour futur a été prédite plusieurs jours plus tôt, et que les données sont simulées.\n\n"
        "== CONTEXTE ACTUEL ==\n" + "\n\n".join(context_chunks if context_chunks else ["(aucun état simulé chargé)"])
    )

    heuristic_response = _offline_chat_summary(state, len(context_chunks))

    if not user_question:
        return {"chat_response": heuristic_response, "messages": messages, "chat_source": "local", "chat_error": None}

    llm = _build_llm(config)
    full_messages: list[BaseMessage] = [SystemMessage(content=system_text)]
    full_messages.extend(messages)
    full_messages.append(HumanMessage(content=user_question))

    chat_source, chat_error = "groq", None
    if llm is None:
        response_text = heuristic_response
        chat_source, chat_error = "local", llm_unavailable_reason(config) or "the LLM could not be built"
    else:
        try:
            response = llm.invoke(full_messages)
            content = getattr(response, "content", None)
            response_text = content if isinstance(content, str) else (str(content) if content is not None else heuristic_response)
        except Exception as exc:  # noqa: BLE001 — on garde la réponse locale, MAIS on dit pourquoi Groq n'a pas répondu
            response_text = heuristic_response
            chat_source, chat_error = "local", f"{type(exc).__name__}: {str(exc).strip()[:280]}"

    new_messages = list(messages) + [HumanMessage(content=user_question), AIMessage(content=response_text)]
    return {"chat_response": response_text, "messages": new_messages, "chat_source": chat_source, "chat_error": chat_error}


# ═══════════════════════════════════════════════════════════════════════
# Construction du graphe
# ═══════════════════════════════════════════════════════════════════════


class VerisMultiAgentGraph:
    """Wrapper autour du StateGraph compilé.

    Expose :
      - config : MultiAgentConfig sous-jacent
      - graph : graphe LangGraph compilé
      - invoke(initial_state, *, simulator_tick_result, run_chat, user_question)
        helper high-level qui gère `simulator_tick_result` et le routage
        optionnel vers chat_node à la fin."""

    def __init__(self, config: Optional[MultiAgentConfig] = None):
        self.config = config or MultiAgentConfig()
        self.graph = build_veris_graph(self.config)

    def invoke(self,
               initial_state: Optional[VerisAgentState] = None,
               *,
               simulator_tick_result: Optional[Dict[str, Any]] = None,
               run_chat: bool = False,
               user_question: Optional[str] = None) -> VerisAgentState:
        state: VerisAgentState = dict(initial_state or {})
        if simulator_tick_result is not None:
            state.setdefault("daily_data", {})
            state["daily_data"]["tick"] = simulator_tick_result
        if user_question is not None:
            state["user_question"] = user_question

        if _LANGGRAPH_AVAILABLE:
            result = self.graph.invoke(state)
        else:
            result = self._invoke_fallback(state, simulator_tick_result=simulator_tick_result)

        if run_chat and result.get("chat_response") is None:
            result.update(chat_node(result, self.config))
        return result

    def _invoke_fallback(self, state: VerisAgentState,
                         simulator_tick_result: Optional[Dict[str, Any]] = None) -> VerisAgentState:
        """Exécution linéaire (sans LangGraph) si langgraph n'est pas
        installé — garantit les tests CI et le fonctionnement minimal."""
        out = dict(state)
        out.update(monitor_node(out, self.config, simulator_tick_result=simulator_tick_result))
        out.update(risk_node(out, self.config))
        score = float((out.get("risk_metrics") or {}).get("risk_score", 0.0))
        if score >= self.config.risk_forecast_threshold:
            out.update(forecast_node(out, self.config))
        out.update(orchestrator_node(out, self.config))
        return out


def build_veris_graph(config: Optional[MultiAgentConfig] = None):
    r"""Construit et compile le StateGraph.

    Flux :
      START -> monitor -> risk -> (forecast?) -> orchestrator -> END
                                       \--> orchestrator (si risque bas)
    Le chat_node est accessible soit comme branche supplementaire, soit
    en mode 'post-invocation' via VerisMultiAgentGraph.invoke(run_chat=True)."""
    cfg = config or MultiAgentConfig()

    if not _LANGGRAPH_AVAILABLE:
        return None

    builder = StateGraph(VerisAgentState)

    builder.add_node("monitor_node", lambda s: monitor_node(s, cfg))
    builder.add_node("risk_node", lambda s: risk_node(s, cfg))
    builder.add_node("forecast_node", lambda s: forecast_node(s, cfg))
    builder.add_node("orchestrator_node", lambda s: orchestrator_node(s, cfg))
    builder.add_node("chat_node", lambda s: chat_node(s, cfg))

    builder.add_edge(START, "monitor_node")
    builder.add_edge("monitor_node", "risk_node")
    builder.add_conditional_edges(
        "risk_node",
        lambda s: _should_run_forecast(s, cfg),
        {"forecast_node": "forecast_node", "orchestrator_node": "orchestrator_node"},
    )
    builder.add_edge("forecast_node", "orchestrator_node")
    builder.add_edge("orchestrator_node", "chat_node")
    builder.add_edge("chat_node", END)

    return builder.compile()

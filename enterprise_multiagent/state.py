from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import BaseMessage


class VerisAgentState(TypedDict, total=False):
    """État partagé du graphe LangGraph pour le Multi-Agent VERIS.

    TypedDict à total=False : tous les champs sont optionnels, le graphe
    peut être invoqué partiellement (ex: seulement le chat_node sur un
    state qui ne contient que messages + un daily_data minimal)."""

    messages: List[BaseMessage]
    current_date: str
    daily_data: Dict[str, Any]
    risk_metrics: Dict[str, Any]
    forecast_metrics: Dict[str, Any]
    # Prévisions des modèles entraînés (résumé de enterprise_forecasting.summary), fournies par l'appelant (UI / API).
    model_forecast: Optional[Dict[str, Any]]
    alerts: List[str]
    final_report: Optional[str]
    risk_summary: Optional[str]
    user_question: Optional[str]
    chat_response: Optional[str]
    # D'où vient la réponse du chat : « groq » (LLM) ou « local » (résumé chiffré) ; et pourquoi le LLM n'a pas répondu.
    chat_source: Optional[str]
    chat_error: Optional[str]

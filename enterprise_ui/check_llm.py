"""Diagnostic de la connexion du chat à Groq.

    python -m enterprise_ui.check_llm

Le verdict ne dépend QUE d'appels réels à Groq :
  1. un appel minimal (clé, modèle et réseau fonctionnent-ils ?) ;
  2. le chemin RÉEL du chat (même prompt système, même contexte que dans le dashboard) : c'est lui qui échoue si la
     requête est trop grosse pour le modèle ou si la limite de débit de Groq est atteinte.
La liste des modèles du compte n'est qu'une INFORMATION : si elle échoue (proxy, antivirus, pare-feu qui coupent une
bibliothèque réseau mais pas une autre), cela n'invalide pas un appel réel réussi.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"


def mask(key: Optional[str]) -> str:
    if not key:
        return "(absente)"
    return key[:4] + "…" + key[-4:] if len(key) > 10 else "(trop courte)"


def _check(name: str, ok: Optional[bool], detail: str) -> Dict[str, Any]:
    """ok : True = bon, False = bloquant, None = avertissement (n'invalide pas le verdict)."""
    return {"name": name, "ok": ok, "detail": detail}


def _http_get(url: str, headers: Dict[str, str], timeout: float) -> Tuple[int, str]:
    """GET avec httpx (la bibliothèque qu'utilise le SDK Groq) ; urllib seulement si httpx est absent."""
    try:
        import httpx
    except ImportError:
        import urllib.error
        import urllib.request
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, ""
    r = httpx.get(url, headers=headers, timeout=timeout)
    return r.status_code, r.text


def list_models(key: str, http_get: Callable = _http_get, timeout: float = 15.0) -> Dict[str, Any]:
    """Liste les modèles du compte. Information seulement. {"ok", "models", "error", "kind"}."""
    try:
        status, body = http_get(GROQ_MODELS_URL, {"Authorization": f"Bearer {key}", "User-Agent": "veris-check-llm"}, timeout)
    except Exception as exc:  # noqa: BLE001 — réseau, SSL, proxy, coupure...
        return {"ok": False, "models": [], "error": f"{type(exc).__name__}: {exc}", "kind": "network"}
    if status == 200:
        try:
            return {"ok": True, "models": sorted(m.get("id", "") for m in json.loads(body).get("data", [])), "error": None, "kind": "ok"}
        except ValueError:
            return {"ok": False, "models": [], "error": "unreadable answer", "kind": "http"}
    return {"ok": False, "models": [], "error": f"HTTP {status}", "kind": "auth" if status in (401, 403) else "http"}


def _probe_state() -> Dict[str, Any]:
    """Un état de chat de taille réaliste (5 horizons, 350 jours d'historique) pour tester le VRAI chemin du chat."""
    lines = [f"+{h} d (xgboost, retrained day 295): over the next {h} days the median daily revenue averages 806 $/day "
             f"(-1.8% vs the last 7 days' mean of 821 $), 24,177 $ in total; realized over the last 60 days: MASE 0.73, "
             f"90% coverage 0.95." for h in (30, 60)] + \
            [f"+{h} d: NO model passes the quality gate (best candidate xgboost: MASE 0.809, 90% coverage 0.937); "
             f"no model forecast is served." for h in (90, 180, 270)]
    summary = {"status": "COMPUTED_MODEL", "summary_lines": lines,
               "llm_text": "\n".join(["Trained-model forecasts (by horizon):"] + [f"- {l}" for l in lines] +
                                     ["Instruction: never present a projection as a model forecast.", "Limits:",
                                      "- Revenue figures come from a simulated company."])}
    return {"messages": [], "user_question": "What does the model forecast for the next 30 days, and what about 90 days?",
            "current_date": "2024-05-15", "daily_data": {"ca_history": [850.0 + (i % 7) * 40 for i in range(350)]},
            "risk_metrics": {"status": "OK", "risk_score": 0.22, "prob_stress_regime": 0.05, "current_ca": 900.0,
                             "ca_median_30d": 855.0}, "model_forecast": summary}


def _real_chat_probe(cfg: Any) -> Dict[str, Any]:
    from enterprise_multiagent import graph as G
    return G.chat_node(_probe_state(), cfg)


def _explain(error: str) -> Optional[str]:
    e = error.lower()
    if "429" in e or "rate limit" in e or "rate_limit" in e or "tokens per" in e:
        return ("Groq rate limit reached (tokens or requests per minute). Wait a minute, lower max_tokens, "
                "or choose a model with a higher limit in GROQ_MODEL_NAME.")
    if "413" in e or "too large" in e or "context length" in e or "maximum context" in e:
        return "The request is too large for this model's limit: choose a model with a larger limit in GROQ_MODEL_NAME."
    if "401" in e or "invalid api key" in e or "invalid_api_key" in e or "authentication" in e:
        return "The key is invalid or revoked: create a new one on console.groq.com and put it in .env (GROQ_API_KEY=...)."
    if "404" in e or "model_not_found" in e or "does not exist" in e or "decommissioned" in e:
        return "The configured model does not exist (or was retired) for your account: set GROQ_MODEL_NAME to a valid model."
    if "connection" in e or "timeout" in e or "timed out" in e:
        return "Groq is unreachable from this machine (proxy, firewall or no internet)."
    return None


def diagnose(config: Any = None, http_get: Callable = _http_get, call_llm: Optional[Callable] = None,
             chat_probe: Optional[Callable] = None) -> Dict[str, Any]:
    from enterprise_multiagent import graph as G
    from enterprise_multiagent.config import MultiAgentConfig

    cfg = config or MultiAgentConfig()
    checks: List[Dict[str, Any]] = []
    tips: List[str] = []

    checks.append(_check("langchain-groq installed", G._GROQ_AVAILABLE, "yes" if G._GROQ_AVAILABLE else "NO -> pip install langchain-groq"))

    env_path = ROOT / ".env"
    env_key = None
    if env_path.exists():
        try:
            from dotenv import dotenv_values
            env_key = (dotenv_values(env_path) or {}).get("GROQ_API_KEY")
        except ImportError:
            pass
    checks.append(_check(".env file", env_path.exists(), str(env_path) if env_path.exists() else f"not found at {env_path}"))
    process_key = os.environ.get("GROQ_API_KEY")
    if env_key and process_key and env_key != process_key:
        checks.append(_check("key source", False, f".env has {mask(env_key)} but the terminal environment has {mask(process_key)}: "
                                                  "the terminal value WINS. Remove the GROQ_API_KEY environment variable or update it."))
        tips.append("Delete the GROQ_API_KEY variable from your terminal / Windows environment variables (it overrides .env).")
    checks.append(_check("key in use", cfg.has_groq_key, mask(cfg.groq_api_key)))
    checks.append(_check("model", True, f"{cfg.default_model} (fallback {cfg.fallback_model})"))

    usable = False
    if not cfg.has_groq_key:
        tips.append("Add GROQ_API_KEY=... to the .env file at the project root, then restart the app.")
    else:
        # --- 1) appel minimal : clé + modèle + réseau
        ping_ok = False
        try:
            llm = (call_llm or (lambda: G._build_llm(cfg)))()
            if llm is None:
                checks.append(_check("minimal call", False, G.llm_unavailable_reason(cfg) or "LLM could not be built"))
            else:
                reply = llm.invoke("Reply with the single word: ok")
                checks.append(_check("minimal call", True, f"Groq answered: {str(getattr(reply, 'content', reply))[:60]!r}"))
                ping_ok = True
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {str(exc).strip()[:300]}"
            checks.append(_check("minimal call", False, msg))
            hint = _explain(msg)
            if hint:
                tips.append(hint)

        # --- 2) chemin RÉEL du chat (même prompt, même contexte)
        chat_ok = False
        if ping_ok:
            try:
                out = (chat_probe or _real_chat_probe)(cfg)
                if out.get("chat_source") == "groq":
                    chat_ok = True
                    checks.append(_check("real chat path", True, "the dashboard chat prompt (5 horizons, full context) is answered by Groq"))
                else:
                    err = out.get("chat_error") or "unknown reason"
                    checks.append(_check("real chat path", False, f"the minimal call works but the chat prompt fails: {err}"))
                    hint = _explain(err)
                    if hint:
                        tips.append(hint)
            except Exception as exc:  # noqa: BLE001
                checks.append(_check("real chat path", False, f"{type(exc).__name__}: {str(exc).strip()[:300]}"))
        usable = ping_ok and chat_ok

        # --- 3) liste des modèles : INFORMATION seulement
        res = list_models(cfg.groq_api_key, http_get=http_get)
        if res["ok"]:
            exists = cfg.default_model in res["models"]
            checks.append(_check("model list", True if exists else None,
                                 f"{len(res['models'])} models; '{cfg.default_model}' " + ("is listed" if exists else "is NOT in the list")))
            if not exists and not usable:
                chat_like = [m for m in res["models"] if not any(x in m for x in ("whisper", "guard", "tts", "playai"))]
                tips.append("Set GROQ_MODEL_NAME in .env to one of: " + ", ".join(chat_like[:12]))
        else:
            checks.append(_check("model list", None, f"unavailable ({res['error']}) — informational only, "
                                                     + ("it does not affect the calls above" if usable else "see the calls above")))
            if res["kind"] == "auth" and not usable:
                tips.append("The key is invalid or revoked: create a new one on console.groq.com and put it in .env (GROQ_API_KEY=...).")

    blocking = [c for c in checks if c["ok"] is False]
    ok = usable and not blocking
    if ok:
        verdict = "Groq is connected: the chat will use it."
    elif usable:
        verdict = "Groq answers, but fix the blocking item(s) above."
    else:
        verdict = "Groq is NOT usable: the chat answers in local mode."
    return {"ok": ok, "checks": checks, "tips": tips, "verdict": verdict}


def main() -> int:
    rep = diagnose()
    print("\nVERIS — Groq diagnostic\n" + "-" * 70)
    for c in rep["checks"]:
        mark = {True: "OK  ", False: "FAIL", None: "WARN"}[c["ok"]]
        print(f"[{mark}] {c['name']:<26} {c['detail']}")
    print("-" * 70 + f"\n{rep['verdict']}")
    for t in rep["tips"]:
        print(f"  -> {t}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

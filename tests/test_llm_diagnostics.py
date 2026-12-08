"""Un échec de Groq ne doit JAMAIS être silencieux : la raison exacte remonte jusqu'à l'utilisateur."""
from __future__ import annotations

import json
import types

import pytest

from enterprise_multiagent import graph as G
from enterprise_multiagent.config import MultiAgentConfig
from enterprise_ui import check_llm as C


def _state():
    return {"messages": [], "user_question": "How is revenue?", "current_date": "2023-10-28",
            "daily_data": {"ca_history": [1000.0] * 70}}


def test_chat_reports_groq_as_the_source_when_it_answers(monkeypatch):
    monkeypatch.setattr(G, "_build_llm", lambda cfg: types.SimpleNamespace(invoke=lambda m: types.SimpleNamespace(content="hello")))
    out = G.chat_node(_state(), MultiAgentConfig(groq_api_key="gsk_x"))
    assert out["chat_source"] == "groq" and out["chat_error"] is None and out["chat_response"] == "hello"


def test_chat_reports_the_exact_error_when_the_call_fails(monkeypatch):
    class Boom:
        def invoke(self, m):
            raise RuntimeError("model `qwen/qwen3.8-27b` does not exist (404)")
    monkeypatch.setattr(G, "_build_llm", lambda cfg: Boom())
    out = G.chat_node(_state(), MultiAgentConfig(groq_api_key="gsk_x"))
    assert out["chat_source"] == "local" and "RuntimeError" in out["chat_error"] and "does not exist" in out["chat_error"]
    assert "Situation on" in out["chat_response"]                            # la réponse locale reste utilisable


def test_chat_explains_a_missing_key_or_package(monkeypatch):
    out = G.chat_node(_state(), MultiAgentConfig(groq_api_key=None))
    assert out["chat_source"] == "local" and "GROQ_API_KEY" in out["chat_error"]
    monkeypatch.setattr(G, "_GROQ_AVAILABLE", False)
    out = G.chat_node(_state(), MultiAgentConfig(groq_api_key="gsk_x"))
    assert "langchain-groq" in out["chat_error"]


def _http(models=None, status=200, raises=None):
    """Faux client HTTP : (status, corps) ou une exception réseau."""
    def get(url, headers, timeout):
        if raises:
            raise raises
        return status, json.dumps({"data": [{"id": m} for m in (models or [])]})
    return get


def _llm(reply="ok", error=None):
    def invoke(m):
        if error:
            raise error
        return types.SimpleNamespace(content=reply)
    return lambda: types.SimpleNamespace(invoke=invoke)


GOOD_CHAT = lambda cfg: {"chat_source": "groq", "chat_error": None}  # noqa: E731


def _cfg(model="qwen/qwen3.8-27b"):
    cfg = MultiAgentConfig(groq_api_key="gsk_abcdefghijkl")
    object.__setattr__(cfg, "default_model", model) if hasattr(cfg, "__dataclass_fields__") else setattr(cfg, "default_model", model)
    return cfg


def _by(rep):
    return {c["name"]: c for c in rep["checks"]}


def test_a_failing_model_list_does_not_invalidate_real_calls():
    """Cas réel : la liste des modèles est coupée par le système (WinError 10054) mais Groq répond à de vrais appels.
    L'ancien outil concluait à tort « Groq inutilisable »."""
    rep = C.diagnose(_cfg(), http_get=_http(raises=ConnectionResetError("[WinError 10054] connection forcibly closed")),
                     call_llm=_llm(), chat_probe=GOOD_CHAT)
    by = _by(rep)
    assert rep["ok"] is True and "connected" in rep["verdict"]
    assert by["model list"]["ok"] is None and "informational" in by["model list"]["detail"]      # avertissement, pas un échec
    assert not any("unreachable" in tip for tip in rep["tips"])


def test_verdict_comes_from_real_calls_when_everything_works():
    rep = C.diagnose(_cfg("llama-3.3-70b-versatile"), http_get=_http(["llama-3.3-70b-versatile"]), call_llm=_llm(), chat_probe=GOOD_CHAT)
    by = _by(rep)
    assert rep["ok"] is True and by["minimal call"]["ok"] and by["real chat path"]["ok"] and by["model list"]["ok"] is True


def test_the_minimal_call_can_work_while_the_real_chat_prompt_fails():
    """Le cas piégeux : un « ok » minimal ne prouve pas que le vrai prompt du chat passe (limite de débit / taille)."""
    bad = lambda cfg: {"chat_source": "local", "chat_error": "RateLimitError: 429 Rate limit reached: tokens per minute (TPM)"}  # noqa: E731
    rep = C.diagnose(_cfg(), http_get=_http(["qwen/qwen3.8-27b"]), call_llm=_llm(), chat_probe=bad)
    by = _by(rep)
    assert rep["ok"] is False and by["minimal call"]["ok"] is True and by["real chat path"]["ok"] is False
    assert "429" in by["real chat path"]["detail"] and any("rate limit" in t.lower() for t in rep["tips"])
    assert "NOT usable" in rep["verdict"]


def test_too_large_request_gets_its_own_advice():
    big = lambda cfg: {"chat_source": "local", "chat_error": "BadRequestError: 413 Request too large for model"}  # noqa: E731
    rep = C.diagnose(_cfg(), http_get=_http([]), call_llm=_llm(), chat_probe=big)
    assert any("too large" in t for t in rep["tips"])


def test_a_revoked_key_is_explained():
    rep = C.diagnose(_cfg(), http_get=_http(status=401), call_llm=_llm(error=RuntimeError("401 invalid_api_key")), chat_probe=GOOD_CHAT)
    assert rep["ok"] is False and any("revoked" in t for t in rep["tips"])
    assert "401" in _by(rep)["minimal call"]["detail"]


def test_a_missing_model_lists_valid_ones():
    rep = C.diagnose(_cfg(), http_get=_http(["llama-3.3-70b-versatile", "qwen/qwen3-32b", "whisper-large-v3"]),
                     call_llm=_llm(error=RuntimeError("404 model_not_found")), chat_probe=GOOD_CHAT)
    assert rep["ok"] is False
    assert any("qwen/qwen3-32b" in t and "whisper" not in t for t in rep["tips"]) or any("does not exist" in t for t in rep["tips"])


def test_network_down_is_explained():
    rep = C.diagnose(_cfg(), http_get=_http(raises=OSError("no route")), call_llm=_llm(error=RuntimeError("Connection error.")), chat_probe=GOOD_CHAT)
    assert rep["ok"] is False and any("unreachable" in t for t in rep["tips"])


def test_diagnostic_warns_when_the_terminal_environment_overrides_the_env_file(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_FROMDOTENV1234\n")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_OLDREVOKED9999")
    rep = C.diagnose(_cfg(), http_get=_http(status=401), call_llm=_llm(error=RuntimeError("401")), chat_probe=GOOD_CHAT)
    src = [c for c in rep["checks"] if c["name"] == "key source"]
    assert src and src[0]["ok"] is False and "WINS" in src[0]["detail"]
    assert any("environment variable" in t.lower() or "Windows" in t for t in rep["tips"])


def test_no_key_is_explained():
    rep = C.diagnose(MultiAgentConfig(groq_api_key=None))
    assert rep["ok"] is False and any(".env" in t for t in rep["tips"])


def test_the_probe_state_has_a_realistic_size_and_the_model_block():
    s = C._probe_state()
    assert "[" not in s["model_forecast"]["llm_text"][:0] and s["model_forecast"]["llm_text"].count("\n") >= 8
    assert len(s["daily_data"]["ca_history"]) == 350 and "NO model passes" in s["model_forecast"]["llm_text"]


def test_http_helper_reports_status_and_wraps_network_errors():
    assert C.list_models("k", http_get=_http(["a", "b"]))["models"] == ["a", "b"]
    assert C.list_models("k", http_get=_http(status=403))["kind"] == "auth"
    r = C.list_models("k", http_get=_http(raises=ConnectionResetError("reset")))
    assert r["ok"] is False and r["kind"] == "network" and "ConnectionResetError" in r["error"]

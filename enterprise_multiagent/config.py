from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class MultiAgentConfig:
    """Configuration centrale du Multi-Agent VERIS.

    Lit les secrets depuis les variables d'environnement (fichier .env
    supporté via python-dotenv s'il est installé). Modélisé en dataclass
    plutôt qu'en simple dict pour que les tests puissent l'instancier
    facilement sans toucher aux variables d'environnement globales."""

    groq_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("GROQ_API_KEY")
    )
    default_model: str = field(
        default_factory=lambda: os.environ.get("GROQ_MODEL_NAME", "qwen/qwen3.8-27b")
    )
    fallback_model: str = "allam-2-7b"
    risk_forecast_threshold: float = 0.60
    temperature: float = 0.1
    max_tokens: int = 1024

    def model(self, prefer_fallback: bool = False) -> str:
        return self.fallback_model if prefer_fallback else self.default_model

    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key)

"""État partagé du dashboard : génération des données EN ARRIÈRE-PLAN.

Pourquoi ce module : avant, `python -m enterprise_ui.app` générait le
dataset (plusieurs dizaines de secondes sur un portable) AVANT de lancer
le serveur, sans afficher quoi que ce soit — impossible de savoir si le
programme tournait ou était planté. Maintenant le serveur démarre tout de
suite, la génération tourne dans un thread, et l'interface affiche
« Generating data… » puis s'active toute seule.

Un dataset déjà généré pour un profil (type, scénario, revenu mensuel de
base) est mis en cache : repasser dessus est instantané.
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from enterprise_generator.config import EnterpriseProfile
from enterprise_forecasting.precompute import SELECTION_DAYS
from enterprise_forecasting.store import ForecastStore
from enterprise_generator.engine import generate
from simulation.stream_simulator import StreamSimulator

DEFAULT_DAYS = int(os.environ.get("VERIS_SIM_DAYS", "1500"))
BASE_REVENUE = 85000.0
CACHE_VERSION = "v2"   # changements d'identité des simulateurs et de révalidation O-01
CACHE_DIR = Path(os.environ.get("VERIS_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".veris_cache")))
DEFAULT_COMPANY = "retail"
DEFAULT_SCENARIO = "realiste"

Key = Tuple[str, str, int, float]


def normalize_base_revenue(value: Any) -> float:
    """Valide et normalise le revenu mensuel, exprimé en unités monétaires."""
    try:
        amount = round(float(value), 2)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("Base revenue must be a positive number.") from None
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("Base revenue must be a positive number.")
    return amount


def cache_path_for(
    company: str,
    scenario: str,
    days: int,
    base_revenue: float = BASE_REVENUE,
) -> Path:
    amount = normalize_base_revenue(base_revenue)
    # Keep the original filename so existing 85,000 caches remain reusable.
    suffix = ""
    if amount != BASE_REVENUE:
        token = f"{amount:.2f}".rstrip("0").rstrip(".").replace(".", "p")
        suffix = f"_base{token}"
    return CACHE_DIR / (
        f"forecasts_{company}_{scenario}_{days}d{suffix}_seed42_sel{SELECTION_DAYS}_{CACHE_VERSION}.sqlite"
    )


def make_profile(
    company: str,
    scenario: str,
    days: int,
    base_revenue: float = BASE_REVENUE,
) -> EnterpriseProfile:
    return EnterpriseProfile(
        type_entreprise=company,
        scenario=scenario,
        horizon_simulation_jours=days,
        nb_produits=12,
        nb_services=2,
        nb_canaux=3,
        nb_filiales=3,
        ca_mensuel_base=normalize_base_revenue(base_revenue),
        seed=42,
    )


class EngineState:
    def __init__(
        self,
        company: str = DEFAULT_COMPANY,
        scenario: str = DEFAULT_SCENARIO,
        days: int = DEFAULT_DAYS,
        base_revenue: float = BASE_REVENUE,
    ):
        self._lock = threading.Lock()
        self._cache: Dict[Key, StreamSimulator] = {}
        self._stores: Dict[Key, ForecastStore] = {}
        self.forecasts: Optional[ForecastStore] = None
        # État de lecture AUTORITAIRE côté serveur. Avant, « en lecture / en pause » vivait seulement dans le
        # navigateur : un tick déjà en cours réécrivait « en lecture » après un clic sur Pause (course entre
        # deux callbacks) et la simulation continuait. Ici, un verrou garantit qu'un seul callback modifie l'état.
        self.play_lock = threading.RLock()
        self.jour = -1
        self.playing = False
        self.company = company
        self.scenario = scenario
        self.days = days
        self.base_revenue = normalize_base_revenue(base_revenue)
        self.status = "idle"          # idle | loading | ready | error
        self.sim: Optional[StreamSimulator] = None
        self.gen_id = 0               # change à chaque nouveau dataset installé
        self.started_at: Optional[float] = None
        self.error: Optional[str] = None

    # -- API publique ---------------------------------------------------
    def request(self, company: str, scenario: str, base_revenue: Optional[float] = None) -> None:
        """Demande (si besoin) un nouveau dataset ; non bloquant."""
        with self._lock:
            requested_base = self.base_revenue if base_revenue is None else normalize_base_revenue(base_revenue)
            key: Key = (company, scenario, self.days, requested_base)
            same_target = (company, scenario, requested_base) == (self.company, self.scenario, self.base_revenue)
            if same_target and self.status in ("ready", "loading"):
                return
            self.company, self.scenario, self.base_revenue = company, scenario, requested_base
            self.error = None
            if self.forecasts is not None:      # on libère le processeur pour la génération
                self.forecasts.stop()
                self.forecasts = None
            if key in self._cache:
                self._activate(self._cache[key], self._stores[key])
                return
            self.status = "loading"
            self.sim = None
            self.started_at = time.time()
            threading.Thread(target=self._build, args=(key,), daemon=True).start()

    def info(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = (time.time() - self.started_at) if (self.status == "loading" and self.started_at) else 0.0
            return {
                "status": self.status,
                "gen_id": self.gen_id,
                "n_dates": int(self.sim.n_dates) if self.sim is not None else 0,
                "company": self.company,
                "scenario": self.scenario,
                "base_revenue": self.base_revenue,
                "elapsed": round(elapsed, 1),
                "error": self.error,
            }

    # -- interne --------------------------------------------------------
    def _activate(self, sim: StreamSimulator, store: ForecastStore) -> None:
        """À appeler verrou pris : installe un dataset et relance son travailleur de prévisions."""
        self.sim = sim
        self.forecasts = store
        with self.play_lock:
            self.jour, self.playing = -1, False
        store.start()
        self.status = "ready"
        self.gen_id += 1

    def _build(self, key: Key) -> None:
        company, scenario, days, base_revenue = key
        try:
            # import local : évite un import circulaire au chargement du module
            from enterprise_ui.sim_bridge import full_ca_series, full_feature_set

            dataset = generate(make_profile(company, scenario, days, base_revenue))
            sim = StreamSimulator(dataset_complet=dataset, engine_postgres=None)
            full_ca_series(sim)  # calcul unique, pour que le 1er clic soit instantané
            store = ForecastStore(
                full_feature_set(sim), sim.dates,
                cache_path=cache_path_for(company, scenario, days, base_revenue),
            )
        except Exception as exc:  # pragma: no cover - remonté à l'UI
            with self._lock:
                if (self.company, self.scenario, self.days, self.base_revenue) == key:
                    self.status = "error"
                    self.error = f"{type(exc).__name__}: {exc}"
            return
        with self._lock:
            self._cache[key] = sim
            self._stores[key] = store
            if (self.company, self.scenario, self.days, self.base_revenue) == key:  # l'utilisateur n'a pas changé d'avis entre-temps
                self._activate(sim, store)


ENGINE = EngineState()

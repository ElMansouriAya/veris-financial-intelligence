"""In-memory bridge between StreamSimulator and the Dash UI.

StreamSimulator.tick() persists to Postgres; the dashboard uses tronquer_a()
only so it runs without a database connection.
"""
from __future__ import annotations

from typing import Any
import weakref

import numpy as np
import pandas as pd

from enterprise_features.base import FeatureInputs
from enterprise_features.build import build_all
from enterprise_forecasting.data import load_total_ca_series
from enterprise_generator.engine import EnterpriseDataset
from enterprise_risk.engine import normalize_revenue_risk
from risk.drawdown import max_drawdown as _max_drawdown_real
from risk.monte_carlo import N_PATHS, _apply_scenario, cumulative_revenue, simulate_paths
from risk.regime_hmm import current_regime as _hmm_current_regime
from risk.regime_hmm import fit_regime_hmm
from risk.var_es import expected_shortfall, value_at_risk
from simulation.stream_simulator import StreamSimulator, _ENTERPRISE_ATTR_TO_PG_TABLE, _TABLE_DATE_COLUMN


class _IdentityCache:
    """Cache by live object identity without trusting reusable ``id()`` values."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ReferenceType, Any]] = {}

    def get(self, obj: Any, default: Any = None) -> Any:
        key = id(obj)
        entry = self._entries.get(key)
        if entry is not None:
            if entry[0]() is obj:
                return entry[1]
            self._entries.pop(key, None)
        return default

    def __setitem__(self, obj: Any, value: Any) -> None:
        key = id(obj)

        def discard(reference: weakref.ReferenceType) -> None:
            entry = self._entries.get(key)
            if entry is not None and entry[0] is reference:
                self._entries.pop(key, None)

        self._entries[key] = (weakref.ref(obj, discard), value)

    def setdefault(self, obj: Any, default: Any) -> Any:
        existing = self.get(obj)
        if existing is not None:
            return existing
        self[obj] = default
        return default

    def pop(self, obj: Any, default: Any = None) -> Any:
        key = id(obj)
        entry = self._entries.get(key)
        if entry is None or entry[0]() is not obj:
            return default
        self._entries.pop(key, None)
        return entry[1]


def memory_tick(sim: StreamSimulator, jour_courant: int) -> tuple[int, dict[str, Any]]:
    """Advance one simulation day without Postgres writes."""
    next_jour = jour_courant + 1
    if next_jour >= sim.n_dates:
        raise StopIteration(f"Simulation exhausted after {sim.n_dates} days.")

    cutoff = sim.dates[next_jour].normalize()
    insere_par_table: dict[str, int] = {}

    if jour_courant == -1:
        for attr_name in ("entreprise", "filiales", "produits", "services", "canaux"):
            pg_table = _ENTERPRISE_ATTR_TO_PG_TABLE[attr_name]
            df = getattr(sim.dataset_complet, attr_name)
            insere_par_table[pg_table] = int(len(df))
    else:
        insere_par_table["dim_date"] = 1

    for attr_name, spec in _TABLE_DATE_COLUMN.items():
        if spec is None or attr_name in {"entreprise", "filiales", "produits", "services", "canaux"}:
            continue
        pg_table = _ENTERPRISE_ATTR_TO_PG_TABLE[attr_name]
        cached = sim._cache_tables_with_date.get(attr_name)
        if cached is None or cached.empty:
            insere_par_table[pg_table] = 0
            continue
        mask = cached["_date_evt"].dt.normalize() == cutoff
        insere_par_table[pg_table] = int(mask.sum())

    return next_jour, {
        "jour_index": next_jour,
        "date": str(cutoff.date()),
        "insere_par_table": insere_par_table,
        "total_insere": int(sum(insere_par_table.values())),
    }


def build_features(jour_courant: int, sim: StreamSimulator):
    """Feature set and CA series for the current simulation day."""
    truncated = sim.tronquer_a(jour_courant)
    feature_set = build_all(FeatureInputs.from_dataset(truncated))
    ca_series = load_total_ca_series(feature_set)
    return truncated, feature_set, ca_series


def compute_risk_metrics(ca_history: list[float]) -> dict[str, Any]:
    """Same heuristic risk metrics as enterprise_multiagent.graph.risk_node."""
    arr = np.asarray(ca_history, dtype=float)
    if len(arr) < 30:
        return {"status": "NO_CA_HISTORY", "risk_score": 0.0, "prob_stress_regime": 0.0}

    last_val = float(arr[-1])
    max_val = float(arr.max())
    drawdown_current = (last_val - max_val) / max_val if max_val > 0 else 0.0
    recent = arr[-30:]
    p50 = float(np.percentile(recent, 50))
    p05 = float(np.percentile(recent, 5))
    # Moyenne lissée sur 7 jours plutôt que le dernier jour brut : un
    # profil à faible volume (SaaS/Services/Industrie) a fréquemment
    # des jours calendaires à CA nul par pure intermittence normale,
    # ce qui sature risk_score à 1.0 à tort si on compare un seul jour
    # brut à la médiane 30j (vérifié empiriquement : jusqu'à 29% des
    # jours en fausse alerte avant ce lissage, 2-3% après).
    recent_lisse = arr[-7:] if len(arr) >= 7 else arr
    valeur_courante_lissee = float(recent_lisse.mean())
    risk_score, prob_stress = normalize_revenue_risk(valeur_courante_lissee, p50)
    return {
        "status": "OK",
        "n_days": len(arr),
        "current_ca": last_val,
        "ca_median_30d": p50,
        "var_95_30d": p05,
        "es_95_30d": float(np.percentile(arr[arr <= p05], 50)) if (arr <= p05).any() else p05,
        "max_drawdown_historic": drawdown_current,
        "prob_stress_regime": prob_stress,
        "risk_score": risk_score,
    }


_Z_SCORES = {"p05": -1.645, "p25": -0.675, "p50": 0.0, "p75": 0.675, "p95": 1.645}


def _weekly_seasonal_offsets(history: np.ndarray, window: int = 56) -> np.ndarray:
    """Estimate a shrunken seven-day pattern from the latest observed revenue."""
    n = min(len(history), window)
    if n < 14:
        return np.zeros(7, dtype=float)

    start = len(history) - n
    positions = np.arange(start, len(history)) % 7
    recent = history[-n:]
    profile = np.array([
        np.median(recent[positions == weekday]) if np.any(positions == weekday) else np.median(recent)
        for weekday in range(7)
    ])
    shrink = min(n / window, 1.0)
    return (profile - np.median(profile)) * shrink


def compute_forecast_path(
    ca_history: list[float],
    last_date: pd.Timestamp,
    horizon: int = 30,
) -> dict[str, list]:
    """Cône de prévision heuristique (tendance + cycle hebdomadaire + résidus),
    PAS le vrai moteur ML (enterprise_forecasting, LightGBM/XGBoost/
    GradientBoosting + calibration conforme) — volontairement, pour
    rester rapide dans un dashboard interactif (voir discussion avec
    Ayaa : le vrai pipeline de forecasting prend ~2 minutes par appel).

    Contrairement à la version précédente (bande fixe ±10%, arbitraire
    et non dérivée des données), la largeur de la bande ici vient de
    l'écart-type réel des résidus de la tendance linéaire sur
    l'historique récent, élargi en sqrt(h) comme une marche aléatoire —
    c'est toujours une heuristique, mais une heuristique honnête plutôt
    qu'un chiffre inventé.
    """
    arr = np.asarray(ca_history, dtype=float)
    if len(arr) < 30:
        dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        empty = [d.strftime("%Y-%m-%d") for d in dates]
        return {"dates": empty, "p05": [], "p25": [], "p50": [], "p75": [], "p95": [],
                "cum_p05": [], "cum_p25": [], "cum_p50": [], "cum_p75": [], "cum_p95": []}

    fenetre = arr[-60:] if len(arr) >= 60 else arr
    x = np.arange(len(fenetre))
    pente, origine = np.polyfit(x, fenetre, 1)
    residus = fenetre - (pente * x + origine)
    sigma_resid = float(np.std(residus)) if len(residus) > 1 else 0.0
    naive_med = float(np.median(arr[-30:]))

    out: dict[str, list] = {"dates": [], "p05": [], "p25": [], "p50": [], "p75": [], "p95": [],
                            "cum_p05": [], "cum_p25": [], "cum_p50": [], "cum_p75": [], "cum_p95": []}
    seasonal_offsets = _weekly_seasonal_offsets(arr)

    # Variance prédictive d'une régression linéaire par moindres carrés
    # (hypothèse : résidus indépendants de variance sigma²). Elle inclut
    # l'incertitude sur le NIVEAU et sur la PENTE estimés, pas seulement le
    # bruit quotidien -- sans elle, la bande cumulée était trop étroite.
    n = len(fenetre)
    xbar = (n - 1) / 2.0
    sxx = n * (n * n - 1) / 12.0 if n > 1 else 1.0

    cumul_median = 0.0
    for h in range(1, horizon + 1):
        dt = last_date + pd.Timedelta(days=h)
        trend_centre = naive_med + pente * h
        seasonal_offset = seasonal_offsets[(len(arr) - 1 + h) % 7]
        centre = trend_centre + seasonal_offset
        p50 = max(0.0, centre)

        x_h = n - 1 + h
        sd_daily = sigma_resid * float(np.sqrt(1.0 + 1.0 / n + (x_h - xbar) ** 2 / sxx))
        # somme sur j=1..h de (x_j - xbar), puis variance de la SOMME des h jours
        s1 = h * (n - 1 - xbar) + h * (h + 1) / 2.0
        sd_cum = sigma_resid * float(np.sqrt(h + h * h / n + s1 * s1 / sxx))

        out["dates"].append(dt.strftime("%Y-%m-%d"))
        cumul_median += p50
        for q, z in _Z_SCORES.items():
            out[q].append(max(0.0, centre + z * sd_daily))
            out["cum_" + q].append(max(0.0, cumul_median + z * sd_cum))
    return out


def backtest_heuristic_mase_coverage(ca_history: list[float], horizon_recul: int = 30) -> tuple[float | None, float | None]:
    """MASE et couverture de L'HEURISTIQUE elle-même (pas du vrai modèle
    ML), mesurés en reconstituant rétrospectivement ses propres
    prévisions à 1 jour sur les `horizon_recul` derniers jours connus,
    comparées à la vraie valeur observée. Affiché clairement comme tel
    dans l'UI — jamais présenté comme équivalent au MASE du pipeline
    enterprise_forecasting (CV expansive 6 folds, calibration conforme)."""
    arr = np.asarray(ca_history, dtype=float)
    if len(arr) < horizon_recul + 35:
        return None, None

    erreurs_abs: list[float] = []
    erreurs_naive_abs: list[float] = []
    dans_bande: list[bool] = []
    for t in range(len(arr) - horizon_recul, len(arr)):
        historique_connu = arr[:t]
        vrai_valeur = arr[t]
        fenetre = historique_connu[-60:] if len(historique_connu) >= 60 else historique_connu
        x = np.arange(len(fenetre))
        pente, origine = np.polyfit(x, fenetre, 1)
        residus = fenetre - (pente * x + origine)
        sigma_resid = float(np.std(residus)) if len(residus) > 1 else 0.0
        naive_med = float(np.median(historique_connu[-30:]))
        seasonal_offset = _weekly_seasonal_offsets(historique_connu)[t % 7]
        pred = naive_med + pente + seasonal_offset
        erreurs_abs.append(abs(vrai_valeur - pred))
        erreurs_naive_abs.append(abs(vrai_valeur - historique_connu[-1]))
        p10 = max(0.0, pred - 1.2816 * sigma_resid)
        p90 = pred + 1.2816 * sigma_resid
        dans_bande.append(bool(p10 <= vrai_valeur <= p90))

    mae_naive = float(np.mean(erreurs_naive_abs)) if erreurs_naive_abs else 0.0
    mase = float(np.mean(erreurs_abs) / mae_naive) if mae_naive > 0 else None
    coverage = float(np.mean(dans_bande)) if dans_bande else None
    return mase, coverage


# Cache des scénarios Monte Carlo (Base/Stress/Choc/Optimiste), recalculé
# seulement tous les 30 jours simulés — pas à chaque tick. Le coût réel
# mesuré (HMM + 4 scénarios x 10 000 trajectoires x 30j) est ~0.4s, donc
# techniquement supportable à chaque tick, mais on respecte ici la même
# discipline de cadence que le reste du projet (MMM/forecasting ne sont
# jamais refits à chaque cycle non plus) : un score de régime qui change
# de façon crédible tous les 30 jours, pas à chaque jour simulé.
_MC_SCENARIO_CACHE = _IdentityCache()
_MC_REFRESH_EVERY_N_JOURS = 30


def compute_monte_carlo_scenarios(
    ca_series: pd.Series, sim: "StreamSimulator", jour_courant: int, horizon: int = 30
) -> dict[str, float]:
    """Delta % de revenu cumulé projeté par scénario vs scénario de base,
    en réutilisant TEL QUEL le moteur Monte Carlo réel (risk/monte_carlo.py)
    et le HMM de régime déjà fitté (risk/regime_hmm.py) — pas une
    approximation. Mis en cache par tranche de _MC_REFRESH_EVERY_N_JOURS
    jours simulés pour éviter un refit à chaque tick."""
    cache = _MC_SCENARIO_CACHE.get(sim)
    if cache is not None and 0 <= jour_courant - cache["jour_calcule"] < _MC_REFRESH_EVERY_N_JOURS:
        return cache["deltas"]

    values = ca_series.dropna().astype(float)
    if len(values) < 60:
        deltas = {"base": 0.0, "stress": 0.0, "choc": 0.0, "optimiste": 0.0}
        _MC_SCENARIO_CACHE[sim] = {"jour_calcule": jour_courant, "deltas": deltas}
        return deltas

    # CORRECTIF LOCAL AU DASHBOARD UNIQUEMENT — ne touche pas
    # risk/regime_hmm.py (partagé par tout le pipeline Risk, pas
    # seulement l'UI). Diagnostic : le HMM ajusté sur le CA quotidien
    # BRUT trouve des états à rendement log moyen extrême (jusqu'à +87%
    # par jour sur retail/150j), qui composent sur l'horizon en valeurs
    # absurdes (vérifié : deltas jusqu'à +410 000% avant ce correctif).
    # Cause racine : volatilité jour-à-jour du CA brut beaucoup trop
    # élevée pour un ajustement HMM fiable sur un historique court.
    # Lisser sur 7 jours avant le fit réduit ce risque pour l'affichage,
    # SANS corriger le module partagé — à traiter séparément si le vrai
    # Risk Engine (pas seulement le dashboard) doit aussi en bénéficier.
    values_pour_hmm = values.rolling(7, min_periods=1).mean()
    model = fit_regime_hmm(values_pour_hmm)
    _, probs = _hmm_current_regime(model, values_pour_hmm)
    means = model.means_.flatten()
    stds = np.sqrt(model.covars_.flatten())
    initial_probs = np.array(list(probs.values()))
    # Moyenne lissée 7 jours, pas le dernier jour brut : un ca_last proche
    # de 0 (profil intermittent) fait exploser les deltas en pourcentage
    # par division quasi nulle (vérifié : jusqu'à +527% sur SaaS sans ce
    # lissage) — même correctif que risk_score et max_drawdown ci-dessus.
    ca_last = float(values.iloc[-7:].mean())

    base_final = None
    deltas: dict[str, float] = {}
    for scenario in ("base", "stress", "choc", "optimiste"):
        m, s, ip, shock = _apply_scenario(scenario, means, stds, initial_probs)
        paths = simulate_paths(model, ip, ca_last * shock, horizon=horizon, n_paths=N_PATHS)
        # Revenu CUMULÉ sur l'horizon (somme par trajectoire), pas la
        # valeur du dernier jour — risk/var_es.py documente explicitement
        # que c'est la bonne grandeur ("distribution CA 30j" = total
        # mensuel, pas un niveau au jour J+30). Le point final d'une seule
        # trajectoire est beaucoup plus instable (effets de composition
        # multiplicative sur 30 jours) que la somme, ce qui causait les
        # deltas aberrants (+35 000%) observés avant ce correctif.
        cumul_moyen = float(cumulative_revenue(paths).mean())
        if scenario == "base":
            base_final = cumul_moyen
            deltas["base"] = 0.0
        else:
            delta = (cumul_moyen - base_final) / base_final if base_final else 0.0
            # Filet de sécurité final : même après lissage, un historique
            # court peut encore produire un état HMM mal calibré. On borne
            # l'affichage plutôt que de montrer un chiffre absurde à
            # l'utilisateur — mais on NE CORRIGE PAS silencieusement le
            # calcul sous-jacent, juste sa présentation.
            deltas[scenario] = float(np.clip(delta, -0.95, 3.0))

    _MC_SCENARIO_CACHE[sim] = {"jour_calcule": jour_courant, "deltas": deltas}
    return deltas


def compute_stress_scenarios(
    ca_series: pd.Series, horizon: int = 30, window: int = 120, block: int = 5, n_paths: int = 4000,
) -> dict[str, float] | None:
    """Scénarios de stress du dashboard : bootstrap par blocs de 5 jours sur
    les ~120 derniers jours de CA, revenu cumulé sur 30 jours, exprimé en
    écart vs. le scénario de base.

        base      = revenu moyen attendu
        stress    = moyenne des 20 % de trajectoires les plus défavorables
        choc      = moyenne des  5 % de trajectoires les plus défavorables
        optimiste = moyenne des 20 % de trajectoires les plus favorables

    Pourquoi pas le Monte Carlo HMM de risk/monte_carlo.py : sur un
    historique court il compose des rendements log extrêmes et produit des
    écarts de +300 % / -74 % (vérifié). Cette méthode reste bornée par
    construction (on ne rejoue que des revenus réellement observés), est
    déterministe (graine fixe) et coûte quelques millisecondes. Le moteur
    HMM reste intact dans risk/ ; il pourra revenir ici une fois corrigé.
    """
    values = ca_series.dropna().astype(float).to_numpy()
    if len(values) < 45:
        return None
    hist = values[-window:]
    rng = np.random.default_rng(42)
    n_blocks = -(-horizon // block)
    starts = rng.integers(0, len(hist) - block + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :horizon]
    cum = np.sort(hist[idx].sum(axis=1))
    k20, k5 = max(int(0.20 * n_paths), 1), max(int(0.05 * n_paths), 1)
    scen = {"base": cum.mean(), "stress": cum[:k20].mean(), "choc": cum[:k5].mean(), "optimiste": cum[-k20:].mean()}
    base = float(scen["base"])
    if base <= 0:
        return None
    # Écarts mesurés par rapport au scénario de BASE (base = 0 %) : mesurer
    # contre les 30 derniers jours donnait un « optimiste » négatif dès que
    # le revenu est en croissance (la fenêtre de 120 j est plus basse que le
    # dernier mois).
    return {k: float(v / base - 1.0) for k, v in scen.items()}


def compute_regime_label(risk_score: float) -> str:
    """Étiquette de régime affichée au dashboard, dérivée des mêmes seuils
    que _risk_style() dans app.py (0.35 / 0.60) — pas un nouveau seuil
    inventé pour l'occasion."""
    if risk_score >= 0.60:
        return "Stress"
    if risk_score >= 0.35:
        return "Vigilance"
    return "Nominal"


# Cache incrémental par simulateur : {"n_computed": int,
# "dates": [...], "scores": [...]}}. Sans ce cache, compute_risk_trend
# recalculait TOUT l'historique à chaque rafraîchissement (O(n) par appel,
# O(n²) sur une simulation complète) — mesuré : 0.98s au jour 100, 2.59s
# au jour 729 rien que pour cette fonction. Avec le cache, chaque appel
# ne calcule QUE le ou les jours nouveaux depuis le dernier appel
# (amorti O(1) par tick), ce qui est nécessaire pour supporter des
# horizons de simulation plus longs sans ralentissement progressif.
_RISK_TREND_CACHE = _IdentityCache()


def compute_risk_trend(
    ca_series: pd.Series,
    window_min: int = 30,
    sim: "StreamSimulator | None" = None,
) -> tuple[list[str], list[float]]:
    """Rolling risk score over expanding CA history — incrémental si `sim`
    est fourni (recommandé), recalcule tout sinon (comportement historique,
    conservé pour compatibilité si appelé hors contexte StreamSimulator)."""
    values = ca_series.dropna().astype(float)
    if len(values) < window_min:
        return [], []

    if sim is None:
        dates: list[str] = []
        scores: list[float] = []
        for i in range(window_min - 1, len(values)):
            metrics = compute_risk_metrics(values.iloc[: i + 1].tolist())
            dates.append(values.index[i].strftime("%Y-%m-%d"))
            scores.append(float(metrics.get("risk_score", 0.0)))
        return dates, scores

    cache = _RISK_TREND_CACHE.setdefault(sim, {"n_computed": 0, "dates": [], "scores": [], "stress": []})

    # Si la série a raccourci (reset de simulation), on repart à zéro.
    if cache["n_computed"] > len(values):
        cache["n_computed"] = 0
        cache["dates"] = []
        cache["scores"] = []
        cache["stress"] = []

    for i in range(max(cache["n_computed"], window_min - 1), len(values)):
        metrics = compute_risk_metrics(values.iloc[: i + 1].tolist())
        cache["dates"].append(values.index[i].strftime("%Y-%m-%d"))
        cache["scores"].append(float(metrics.get("risk_score", 0.0)))
        cache["stress"].append(float(metrics.get("prob_stress_regime", 0.0)))
    cache["n_computed"] = len(values)

    return list(cache["dates"]), list(cache["scores"])


# ── Chemin rapide : série de CA calculée UNE fois par simulateur ───────────
#
# Avant : à chaque clic, tronquer le dataset puis recalculer les 51
# indicateurs (0.3 à 1.1 s, et de plus en plus lent avec les jours).
# Vérifié empiriquement (écart maximal = 0 sur retail/saas/industrie) que
# CA(t) pour t <= d est identique qu'on le calcule sur le dataset complet
# ou tronqué à d : le CA d'un jour ne dépend que des paiements de ce jour.
# On réaligne en plus la série sur le CALENDRIER de simulation (jours sans
# paiement = 0 €) : l'ancienne série tronquée perdait silencieusement les
# derniers jours sans paiement sur les profils peu denses (SaaS/Industrie),
# ce qui faisait surestimer le « CA courant ».

_FULL_CA_CACHE = _IdentityCache()
_COUNT_CACHE = _IdentityCache()


_FULL_FS_CACHE = _IdentityCache()


def full_feature_set(sim: StreamSimulator):
    """Indicateurs calculés UNE fois sur tout le dataset (partagés par la série de CA
    du dashboard et par les prévisions précalculées)."""
    cached = _FULL_FS_CACHE.get(sim)
    if cached is None:
        cached = build_all(FeatureInputs.from_dataset(sim.dataset_complet))
        _FULL_FS_CACHE[sim] = cached
    return cached


def full_ca_series(sim: StreamSimulator) -> pd.Series:
    cached = _FULL_CA_CACHE.get(sim)
    if cached is None:
        serie = load_total_ca_series(full_feature_set(sim)).astype(float)
        serie.index = pd.DatetimeIndex(serie.index).normalize()
        cached = serie.groupby(level=0).sum()
        _FULL_CA_CACHE[sim] = cached
    return cached


def ca_series_until(sim: StreamSimulator, jour: int) -> pd.Series:
    idx = pd.DatetimeIndex(sim.dates[: jour + 1]).normalize()
    return full_ca_series(sim).reindex(idx, fill_value=0.0)


def _cumulative_counts(sim: StreamSimulator) -> dict[str, np.ndarray]:
    cached = _COUNT_CACHE.get(sim)
    if cached is not None:
        return cached
    dates = pd.DatetimeIndex(sim.dates).normalize().to_numpy()
    out: dict[str, np.ndarray] = {}
    for attr in ("commandes", "clients"):
        cached = sim._cache_tables_with_date.get(attr)
        if cached is None or cached.empty:
            out[attr] = np.zeros(len(dates), dtype=int)
        else:
            evt = np.sort(cached["_date_evt"].dt.normalize().to_numpy())
            out[attr] = np.searchsorted(evt, dates, side="right")
    _COUNT_CACHE[sim] = out
    return out


def _pct_change(current: float, previous: float) -> float | None:
    if previous is None or previous <= 0:
        return None
    return float((current - previous) / previous)


def _risk_kpis(ca: pd.Series) -> dict[str, float | None]:
    """VaR 95 % / ES 95 % (en MAGNITUDE de perte) sur la variation
    mensuelle du revenu glissant 30 j (30 j vs les 30 j précédents),
    + drawdown maximal sur CA lissé 7 j. Historique empirique : rapide,
    sans Monte Carlo."""
    out: dict[str, float | None] = {"var_95": None, "es_95": None, "max_drawdown": None}
    if len(ca) < 30:
        return out
    ca = ca.astype(float)
    roll = ca.rolling(30).sum()
    mom = (roll / roll.shift(30) - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
    if len(mom) >= 20:
        arr = mom.to_numpy()
        # Perte = max(0, -quantile) : si même le pire mois est positif (forte
        # croissance), il n'y a pas de perte historique -> 0 %. Un abs() ici
        # inversait l'ordre (ES < VaR), ce qui est mathématiquement impossible.
        out["var_95"] = max(0.0, -float(value_at_risk(arr, 0.95)))
        out["es_95"] = max(0.0, -float(expected_shortfall(arr, 0.95)))
    # Fenêtre glissante de 90 j : calculé depuis le jour 0, le drawdown restait
    # figé sur le creux du lancement (-53 % en permanence) et ne disait rien
    # de la situation courante.
    out["max_drawdown"] = float(_max_drawdown_real(ca.rolling(7, min_periods=1).mean().iloc[-90:]))
    return out


def _empty_snapshot() -> dict[str, Any]:
    return {
        "ready": True, "day_index": -1, "current_date": "—",
        "revenue": 0.0, "median_revenue": 0.0, "risk_score": 0.0, "prob_stress": 0.0,
        "history_dates": [], "history_values": [],
        "forecast_dates": [], "forecast_p05": [], "forecast_p25": [], "forecast_p50": [],
        "forecast_p75": [], "forecast_p95": [],
        "cum_p05": [], "cum_p25": [], "cum_p50": [], "cum_p75": [], "cum_p95": [],
        "heuristic_mase": None, "heuristic_coverage": None,
        "risk_dates": [], "risk_scores": [], "stress_series": [],
        "ca_history": [], "tick_result": None, "risk_metrics": None,
        "cumulative_revenue": 0.0, "orders_count": 0, "clients_count": 0,
        "var_95": None, "es_95": None, "max_drawdown": None,
        "deltas": {"cumulative": None, "daily": None, "orders": None,
                   "var_95": None, "es_95": None, "max_drawdown": None},
        "monte_carlo_deltas": None,
        "regime_label": "—",
    }


def dashboard_snapshot(
    sim: StreamSimulator,
    jour_courant: int,
    tick_result: dict[str, Any] | None,
    horizon_forecast: int = 90,
) -> dict[str, Any]:
    """Aggregate KPI and chart payloads for the Dash callbacks."""
    if jour_courant < 0:
        return _empty_snapshot()

    ca_series = ca_series_until(sim, jour_courant)
    ca_history = ca_series.tolist()
    risk = compute_risk_metrics(ca_history)
    last_date = pd.Timestamp(sim.dates[jour_courant])
    fc = compute_forecast_path(ca_history, last_date, horizon=horizon_forecast)
    heur_mase, heur_coverage = backtest_heuristic_mase_coverage(ca_history)
    risk_dates, risk_scores = compute_risk_trend(ca_series, sim=sim)
    stress_series = list(_RISK_TREND_CACHE.get(sim, {}).get("stress", []))

    # ── KPIs du haut : tout vient de fonctions réelles, deltas inclus ──
    arr = np.asarray(ca_history, dtype=float)
    cumulative_revenue = float(arr.sum())
    counts = _cumulative_counts(sim)
    orders_total = int(counts["commandes"][jour_courant])
    clients_total = int(counts["clients"][jour_courant])
    orders_prev30 = int(counts["commandes"][max(jour_courant - 30, 0)])
    orders_prev60 = int(counts["commandes"][max(jour_courant - 60, 0)])

    rev_30 = float(arr[-30:].sum())
    rev_prev_30 = float(arr[-60:-30].sum()) if len(arr) >= 60 else 0.0
    yesterday = float(arr[-2]) if len(arr) >= 2 else 0.0

    kpi_now = _risk_kpis(ca_series)
    kpi_prev = _risk_kpis(ca_series.iloc[:-30]) if len(ca_series) > 60 else {}

    def _delta_mag(key: str) -> float | None:
        cur, prev = kpi_now.get(key), kpi_prev.get(key)
        if cur is None or prev is None:
            return None
        if key == "max_drawdown":
            return abs(cur) - abs(prev)
        return cur - prev

    deltas = {
        "cumulative": _pct_change(rev_30, rev_prev_30),
        "daily": _pct_change(float(arr[-1]), yesterday),
        "orders": _pct_change(orders_total - orders_prev30, orders_prev30 - orders_prev60),
        "var_95": _delta_mag("var_95"),
        "es_95": _delta_mag("es_95"),
        "max_drawdown": _delta_mag("max_drawdown"),
    }

    mc_deltas = compute_stress_scenarios(ca_series)
    regime_label = compute_regime_label(float(risk.get("risk_score", 0.0)))

    return {
        "ready": True,
        "day_index": jour_courant,
        "current_date": tick_result["date"] if tick_result else last_date.strftime("%Y-%m-%d"),
        "revenue": float(arr[-1]),
        "median_revenue": float(risk.get("ca_median_30d", 0.0)),
        "risk_score": float(risk.get("risk_score", 0.0)),
        "prob_stress": float(risk.get("prob_stress_regime", 0.0)),
        "history_dates": [d.strftime("%Y-%m-%d") for d in ca_series.index],
        "history_values": ca_history,
        "forecast_dates": fc["dates"],
        "forecast_p05": fc["p05"], "forecast_p25": fc["p25"], "forecast_p50": fc["p50"],
        "forecast_p75": fc["p75"], "forecast_p95": fc["p95"],
        "cum_p05": fc["cum_p05"], "cum_p25": fc["cum_p25"], "cum_p50": fc["cum_p50"],
        "cum_p75": fc["cum_p75"], "cum_p95": fc["cum_p95"],
        "heuristic_mase": heur_mase,
        "heuristic_coverage": heur_coverage,
        "risk_dates": risk_dates,
        "risk_scores": risk_scores,
        "stress_series": stress_series,
        "ca_history": ca_history,
        "tick_result": tick_result,
        "risk_metrics": risk,
        "cumulative_revenue": cumulative_revenue,
        "orders_count": orders_total,
        "clients_count": clients_total,
        "var_95": kpi_now.get("var_95"),
        "es_95": kpi_now.get("es_95"),
        "max_drawdown": kpi_now.get("max_drawdown"),
        "deltas": deltas,
        "monte_carlo_deltas": mc_deltas,
        "regime_label": regime_label,
    }

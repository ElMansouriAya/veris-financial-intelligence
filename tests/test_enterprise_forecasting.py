"""
tests/test_enterprise_forecasting.py

Fichier de test de enterprise_forecasting/ -- même exigence que les
deux précédents (Definition of Done, brief §6). Volontairement peu de
tests "lourds" (entraînement réel de modèles) pour rester rapide --
la logique de préparation des données (la vraie nouveauté de ce
module) est testée de façon exhaustive et bon marché séparément.

Lancer avec : pytest tests/test_enterprise_forecasting.py -v
"""
import numpy as np
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_features.base import FeatureInputs
from enterprise_features.build import build_all
from enterprise_forecasting.data import build_training_table, load_total_ca_series, FEATURE_COLUMNS, TARGET_COLUMN
from enterprise_forecasting.engine import (
    forecast_live, select_and_train_best, train_and_evaluate, HORIZONS, MIN_TRAINING_ROWS,
)


@pytest.fixture(scope="module")
def retail_features():
    profile = EnterpriseProfile(type_entreprise="retail", scenario="realiste", horizon_simulation_jours=500, seed=7)
    ds = generate(profile)
    return build_all(FeatureInputs.from_dataset(ds))


# ── 1. Couche données (bon marché, pas d'entraînement de modèle) ──────

def test_target_column_existe(retail_features):
    assert TARGET_COLUMN in retail_features.daily.columns


def test_toutes_les_feature_columns_existent(retail_features):
    manquantes = [c for c in FEATURE_COLUMNS if c not in retail_features.daily.columns]
    assert not manquantes, f"Colonnes absentes de FeatureSet.daily : {manquantes}"


@pytest.mark.parametrize("horizon", [30, 60, 90])
def test_build_training_table_alignement_temporel(retail_features, horizon):
    """y au jour d doit être le CA réellement observé à d+horizon -- pas
    décalé, pas en avance."""
    X, y, dates = build_training_table(retail_features, horizon)
    total_ca = load_total_ca_series(retail_features)
    for i in [0, len(dates) // 2, len(dates) - 1]:
        d = dates.iloc[i]
        attendu = total_ca.get(d + pd.Timedelta(days=horizon))
        if pd.notna(attendu):
            assert np.isclose(y.iloc[i], attendu)


def test_build_training_table_aucune_fuite_future(retail_features):
    """Recalculer sur un horizon tronqué ne doit jamais changer une
    valeur déjà connue -- même vérification structurelle que pour
    enterprise_features (test_aucune_feature_ne_regarde_le_futur)."""
    X_full, y_full, dates_full = build_training_table(retail_features, horizon=30)

    fs_tronque = retail_features
    daily_tronque = fs_tronque.daily.iloc[:200].copy()
    from enterprise_features.build import FeatureSet
    fs_tronque_obj = FeatureSet(
        daily=daily_tronque, catalogue_summary={}, clients_summary={},
        geographie=pd.DataFrame(), divergence_momentum_filiale=pd.DataFrame(),
        concentration_geographique={},
    )
    X_tronque, y_tronque, dates_tronque = build_training_table(fs_tronque_obj, horizon=30)

    commun = min(len(X_tronque), 100)
    pd.testing.assert_frame_equal(
        X_full.iloc[:commun].reset_index(drop=True), X_tronque.iloc[:commun].reset_index(drop=True)
    )


def test_pas_de_nan_apres_dropna(retail_features):
    for horizon in HORIZONS:
        X, y, dates = build_training_table(retail_features, horizon)
        assert not X.isna().any().any()
        assert not y.isna().any()


# ── 2. Entraînement réel (coûteux -- un seul appel complet, réutilisé) ─

@pytest.fixture(scope="module")
def trained_h30(retail_features):
    return train_and_evaluate(retail_features, horizon=30)


@pytest.fixture(scope="module")
def selected_h30(retail_features):
    return select_and_train_best(retail_features, horizon=30)


# ── 2bis. Sélection automatique de famille (compare, choisit, n'entraîne
# le modèle final QUE pour la gagnante -- pas de double CV) ───────────

def test_select_and_train_best_statut(selected_h30):
    assert selected_h30["status"] == "TRAINED"


def test_select_and_train_best_choisit_une_famille_connue(selected_h30):
    from forecasting.model_families import FAMILIES
    assert selected_h30["model_family"] in FAMILIES


def test_select_and_train_best_expose_la_comparaison_complete(selected_h30):
    """La comparaison complète (les 3 familles, pas juste la gagnante)
    doit être exposée -- utile pour comprendre POURQUOI une famille a
    été choisie, pas juste laquelle."""
    from forecasting.model_families import FAMILIES
    assert set(selected_h30["comparison"].keys()) == set(FAMILIES.keys())


def test_select_and_train_best_gagnante_a_le_meilleur_mase_parmi_celles_qui_passent(selected_h30):
    """Si le gate passe, la famille choisie doit avoir le MASE le plus
    bas PARMI celles qui passent elles-mêmes le gate -- pas juste la
    première trouvée."""
    if not selected_h30["passed_gate"]:
        pytest.skip("aucune famille ne passe le gate sur ce tirage -- rien à comparer")
    comparison = selected_h30["comparison"]
    passing_mase = {
        name: s["mase_mean"] for name, s in comparison.items()
        if s.get("mase_mean") is not None and s["mase_mean"] < 0.8
        and s.get("coverage_90_mean") is not None and abs(s["coverage_90_mean"] - 0.90) <= 0.02
    }
    assert selected_h30["model_family"] == min(passing_mase, key=passing_mase.get)


def test_forecast_live_mode_auto_choisit_une_famille_par_horizon(retail_features):
    """Mode par défaut de forecast_live -- vérifie que la comparaison
    tourne réellement (pas juste un nom codé en dur) en confirmant que
    chaque horizon TRAINED/SERVED porte un nom de famille valide."""
    from forecasting.model_families import FAMILIES

    results = forecast_live(retail_features)  # model_family="auto" par défaut
    assert len(results) == len(HORIZONS)
    for r in results:
        if r["status"] in {"TRAINED", "SERVED"}:
            assert r.get("model_family") in FAMILIES


def test_train_and_evaluate_statut(trained_h30):
    assert trained_h30["status"] == "TRAINED"


def test_mase_naive_baseline_sanity_check(trained_h30):
    """Le MASE de la baseline naïve appliquée À ELLE-MÊME doit être
    proche de 1.0 -- sinon la baseline elle-même est buguée (cf.
    commentaire de forecasting/cross_validation.py)."""
    assert 0.8 < trained_h30["cv_summary"]["mase_naive_baseline_mean"] < 1.3


def test_cv_summary_a_les_champs_attendus(trained_h30):
    for champ in ["mase_mean", "coverage_90_mean", "n_folds_evaluated"]:
        assert champ in trained_h30["cv_summary"]
    assert trained_h30["cv_summary"]["n_folds_evaluated"] > 0


def test_gate_coherente_avec_les_seuils_o01(trained_h30):
    """La porte O-01 (CDC) doit être VRAIE seulement si les deux
    conditions sont réunies -- pas approximée. Le critère de croisement,
    ajouté puis retiré (voir forecasting/engine.py pour l'historique
    complet : la cascade monotone garantit désormais l'ordre par
    construction, ce taux ne bloque plus le gate)."""
    cv = trained_h30["cv_summary"]
    attendu = (
        cv.get("mase_mean") is not None and cv["mase_mean"] < 0.8
        and cv.get("coverage_90_mean") is not None
        and abs(cv["coverage_90_mean"] - 0.90) <= 0.02
    )
    assert trained_h30["passed_gate"] == attendu


# ── 3. Prévision servie (réutilise le même appel, ne re-entraîne pas) ─

def test_forecast_live_shape(retail_features):
    results = forecast_live(retail_features, model_family="lightgbm")
    assert len(results) == len(HORIZONS)
    for r in results:
        assert r["status"] in {"TRAINED", "SERVED", "GATE_FAILED_NOT_SERVED",
                                "INSUFFICIENT_DATA", "SKIPPED_INSUFFICIENT_LIVE_HISTORY"}
        if r["status"] == "SERVED":
            assert r["p10"] <= r["p25"] <= r["p50"] <= r["p75"] <= r["p90"], (
                "Les quantiles servis doivent être ordonnés -- sinon l'intervalle n'a pas de sens"
            )


# ── 4. Généricité : le même mécanisme doit fonctionner sur SaaS ───────

def test_saas_atteint_le_seuil_minimal_de_lignes():
    """Pas un test de performance -- juste que le pipeline de données
    fonctionne aussi sur un profil à bien plus faible volume (SaaS)."""
    profile = EnterpriseProfile(type_entreprise="saas", scenario="realiste", horizon_simulation_jours=730, seed=7)
    ds = generate(profile)
    fs = build_all(FeatureInputs.from_dataset(ds))
    X, y, dates = build_training_table(fs, horizon=30)
    assert len(X) >= MIN_TRAINING_ROWS, (
        f"SaaS horizon=730j ne fournit que {len(X)} lignes -- sous le seuil {MIN_TRAINING_ROWS}, "
        f"augmenter l'horizon de simulation si ce profil doit être prévisionné"
    )

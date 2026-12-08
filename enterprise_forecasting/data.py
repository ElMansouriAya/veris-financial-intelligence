"""
Adaptateur de données pour forecasting/ sur le schéma Entreprise.

Remplace forecasting/data.py (requêtes SQL vers clean.fait_ca et
features.ts_features_total) par une lecture directe de
enterprise_features.build.FeatureSet.daily -- même contrat de sortie
(X, y, dates) que build_training_table(), donc tout le reste de
forecasting/ (quantile_models.py, conformal.py, cross_validation.py,
metrics.py, baseline.py) se réutilise SANS AUCUNE MODIFICATION.

Décisions reprises explicitement de forecasting/data.py (mêmes
principes, pas réinventés) :
- Cible = CA en cash-basis NET des frictions (ca_net_apres_frictions),
  équivalent de clean.fait_ca.ca_net -- jamais le CA brut.
- Prévision multi-horizon directe (un jeu de modèles par horizon
  30/60/90j), pas un modèle récursif.
- dropna() sur les colonnes requises avant tout entraînement -- même
  garde-fou qu'avant (ici, la fenêtre pleine de 90j sur
  ca_moyenne_mobile_90j est la principale source de lignes manquantes
  en début d'historique, PAS une feature externe non connectée comme
  variation_ipc/pmi dans l'ancien schéma).

Différence assumée avec l'ancien FEATURE_COLUMNS (à documenter, pas un
oubli) : aucune colonne macro (variation_ipc, pmi,
confiance_consommateur_lag30), aucune colonne sentiment
(score_sentiment_3j_moy, tendance_sentiment_7j), aucune colonne
marketing (depense_adstock_7j_total, taux_conversion_lag_7_total),
aucun Fourier explicite -- ces signaux n'existent pas encore côté
schéma Entreprise (cf. enterprise_features/README.md, catégories F/H
hors périmètre). En contrepartie, ce jeu de features est PLUS riche sur
le comportement transactionnel réel (paiement, retard, tranches) que
l'ancien schéma ne capturait pas du tout.
"""
from __future__ import annotations

import pandas as pd

from enterprise_features.build import FeatureSet

# Sous-ensemble directement comparable à l'ancien forecasting/data.py::
# FEATURE_COLUMNS (même famille CA -- lags, moyennes mobiles, momentum),
# augmenté des features B/C propres au schéma Entreprise (indisponibles
# avant). Toutes ces colonnes existent dans FeatureSet.daily par
# construction (cf. enterprise_features/build.py).
FEATURE_COLUMNS = [
    # Section A -- famille CA, même structure que l'ancien schéma
    "ca_retard_7j", "ca_retard_14j", "ca_retard_21j", "ca_retard_28j", "ca_retard_60j", "ca_retard_90j",
    "ca_moyenne_mobile_7j", "ca_moyenne_mobile_14j", "ca_moyenne_mobile_28j", "ca_moyenne_mobile_90j",
    "ca_std_28j", "ca_min_28j", "ca_max_28j",
    "ca_variation_7j", "ca_variation_28j", "ca_acceleration",
    # Section B -- commandes (nouveau, absent de l'ancien schéma)
    "nombre_commandes_jour", "panier_moyen_jour", "taux_annulation_commandes_7j",
    "croissance_commandes_7j", "croissance_commandes_28j",
    # Section C -- paiements (nouveau)
    "encours_a_recevoir_30j", "taux_defaut_paiement_90j", "taux_retard_paiement_30j",
    "part_paiement_direct", "part_paiement_tranches", "part_paiement_differe",
    # Section E -- clients (nouveau, partiel)
    "nombre_nouveaux_clients_jour",
]

TARGET_COLUMN = "ca_net_apres_frictions"

# Colonnes qu'on exige non-nulles pour entraîner -- toutes, contrairement
# à l'ancien REQUIRED_FEATURE_COLUMNS qui excluait volontairement 2
# colonnes structurellement toujours nulles. Ici, aucune colonne n'est
# structurellement vide : dropna() sur la liste complète est correct.
REQUIRED_FEATURE_COLUMNS = FEATURE_COLUMNS


def load_total_ca_series(feature_set: FeatureSet) -> pd.Series:
    """Équivalent de forecasting.data.load_total_ca_series -- la cible
    observée, indexée par date, jamais dupliquée ailleurs."""
    s = feature_set.daily.set_index("date")[TARGET_COLUMN].sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def build_training_table(feature_set: FeatureSet, horizon: int,
                         feature_columns: "list[str] | None" = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Même contrat que forecasting.data.build_training_table : X =
    features au jour d, y = CA net réel au jour d+horizon."""
    # feature_columns : sous-ensemble optionnel de FEATURE_COLUMNS (par défaut
    # toutes). Sert à exclure une variable sans toucher à la liste globale.
    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    df = feature_set.daily.copy()
    df["date"] = pd.to_datetime(df["date"])

    total_ca = load_total_ca_series(feature_set)
    df["target_date"] = df["date"] + pd.Timedelta(days=horizon)
    df["y"] = df["target_date"].map(total_ca)

    usable = df.dropna(subset=cols + ["y"]).reset_index(drop=True)

    X = usable[cols].astype(float)
    y = usable["y"]
    dates = usable["date"]
    return X, y, dates

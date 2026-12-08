from __future__ import annotations
"""
Familles de modèles de régression quantile, même interface pour
toutes : train_fn(X, y, quantile_levels) -> {niveau: modele_entraine},
predict_fn(models, X) -> {niveau: array de predictions}. Permet de
comparer plusieurs familles avec exactement le même protocole de
validation (forecasting/cross_validation.py), au lieu de n'avoir jamais
challengé le choix initial de LightGBM.

LightGBM est resté le seul candidat jusqu'ici parce que fiabiliser le
pipeline de mesure (croisement de quantiles, gate) est venu d'abord --
comparer des modeles sur des metriques elles-memes pas encore fiables
aurait ete du temps perdu. Maintenant que c'est fait, ce module ouvre
la comparaison.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor

from forecasting.quantile_models import LGBM_PARAMS, QUANTILE_LEVELS


def train_lightgbm(X: pd.DataFrame, y: pd.Series, quantile_levels: tuple = QUANTILE_LEVELS) -> dict:
    """Identique à quantile_models.py::train_quantile_models -- dupliqué
    ici (pas juste réimporté) pour que le registre FAMILIES ci-dessous
    soit auto-suffisant et symétrique entre familles, plutôt que d'avoir
    une famille "spéciale" traitée différemment des autres."""
    models = {}
    for q in quantile_levels:
        model = lgb.LGBMRegressor(objective="quantile", alpha=q, **LGBM_PARAMS)
        model.fit(X, y)
        models[q] = model
    return models


def predict_lightgbm(models: dict, X: pd.DataFrame) -> dict:
    return {q: model.predict(X) for q, model in models.items()}


XGB_PARAMS = dict(
    n_estimators=200,
    max_depth=4,           # même profondeur que LightGBM -- comparaison equitable, pas un avantage de capacite
    learning_rate=0.05,
    min_child_weight=10,   # équivalent XGBoost de min_child_samples, même intention de garde-fou petites données
    random_state=42,       # reproductibilite -- voir quantile_models.py::LGBM_PARAMS pour la justification complete
)


def train_xgboost(X: pd.DataFrame, y: pd.Series, quantile_levels: tuple = QUANTILE_LEVELS) -> dict:
    """XGBoost >= 2.0 supporte reg:quantileerror nativement (verifie
    empiriquement dans ce projet -- pas suppose depuis la doc), API
    similaire à LightGBM (un modèle par niveau de quantile, pas
    d'entrainement joint multi-quantile non plus)."""
    models = {}
    for q in quantile_levels:
        model = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, **XGB_PARAMS)
        model.fit(X, y)
        models[q] = model
    return models


def predict_xgboost(models: dict, X: pd.DataFrame) -> dict:
    return {q: model.predict(X) for q, model in models.items()}


GBR_PARAMS = dict(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    min_samples_leaf=10,
    random_state=42,       # reproductibilite -- voir quantile_models.py::LGBM_PARAMS. C'est precisement cette
    # famille (GradientBoostingRegressor) qui a montre l'instabilite empiriquement avant ce correctif.
)


def train_gradient_boosting(X: pd.DataFrame, y: pd.Series, quantile_levels: tuple = QUANTILE_LEVELS) -> dict:
    """scikit-learn, deja une dependance du projet --
    troisieme famille pour ne pas comparer seulement deux
    implementations tres proches (LightGBM et XGBoost sont toutes deux
    des arbres boostes par histogramme) ; GradientBoostingRegressor
    utilise une construction d'arbre plus classique, un point de
    comparaison different, pas juste un troisieme nom."""
    models = {}
    for q in quantile_levels:
        model = GradientBoostingRegressor(loss="quantile", alpha=q, **GBR_PARAMS)
        model.fit(X, y)
        models[q] = model
    return models


def predict_gradient_boosting(models: dict, X: pd.DataFrame) -> dict:
    return {q: model.predict(X) for q, model in models.items()}


FAMILIES = {
    "lightgbm": (train_lightgbm, predict_lightgbm),
    "xgboost": (train_xgboost, predict_xgboost),
    "gradient_boosting": (train_gradient_boosting, predict_gradient_boosting),
}

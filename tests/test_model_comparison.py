"""Tests de forecasting/model_families.py et model_comparison.py."""
import numpy as np
import pandas as pd
import pytest

from forecasting.model_families import FAMILIES, train_gradient_boosting, train_lightgbm, train_xgboost
from forecasting.model_comparison import select_best_family


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"x1": np.arange(n), "x2": rng.normal(0, 1, n)})
    y = pd.Series(X["x1"] * 2.0 + rng.normal(0, 15, n))
    return X, y


def test_all_families_are_reproducible_across_runs(toy_data):
    """Régression : les trois familles doivent donner EXACTEMENT le
    même résultat sur les mêmes données, à chaque exécution -- trouvé
    en production sans random_state fixé, gradient_boosting donnait un
    coverage_90 différent (0.889 puis 0.861) entre deux exécutions
    identiques sur les mêmes données, changeant si un horizon passait
    le gate ou non. random_state=42 corrige ça pour les trois familles."""
    X, y = toy_data
    for name, (train_fn, predict_fn) in FAMILIES.items():
        models_1 = train_fn(X, y)
        preds_1 = predict_fn(models_1, X)
        models_2 = train_fn(X, y)
        preds_2 = predict_fn(models_2, X)
        for q in preds_1:
            assert np.array_equal(preds_1[q], preds_2[q]), f"famille {name}, niveau {q} : non reproductible"


def test_all_families_produce_all_quantile_levels(toy_data):
    X, y = toy_data
    for name, (train_fn, predict_fn) in FAMILIES.items():
        models = train_fn(X, y)
        assert set(models.keys()) == {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95}, f"famille {name}"
        preds = predict_fn(models, X.iloc[:10])
        assert set(preds.keys()) == {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95}, f"famille {name}"
        for q, arr in preds.items():
            assert len(arr) == 10


def test_families_learn_the_underlying_trend(toy_data):
    """Sanity check minimal : chaque famille doit au moins distinguer
    des points très éloignés (x1=0 vs x1=250), pas juste prédire une
    constante -- pas une comparaison de précision fine, juste une
    preuve que chaque famille apprend quelque chose."""
    X, y = toy_data
    X_test = pd.DataFrame({"x1": [0, 250], "x2": [0.0, 0.0]})
    for name, (train_fn, predict_fn) in FAMILIES.items():
        models = train_fn(X, y)
        preds = predict_fn(models, X_test)
        assert preds[0.50][1] > preds[0.50][0], f"famille {name} ne distingue pas x1=0 de x1=250"


def test_select_best_family_picks_lowest_mase_among_passing():
    comparison = {
        "lightgbm": {"mase_mean": 0.65, "coverage_90_mean": 0.875},   # coverage hors tolerance -> exclu
        "xgboost": {"mase_mean": 0.70, "coverage_90_mean": 0.90},     # passe, mase plus eleve
        "gradient_boosting": {"mase_mean": 0.60, "coverage_90_mean": 0.89},  # passe, meilleur mase
    }
    assert select_best_family(comparison) == "gradient_boosting"


def test_select_best_family_none_when_all_fail():
    comparison = {
        "lightgbm": {"mase_mean": 0.95, "coverage_90_mean": 0.99},
        "xgboost": {"mase_mean": 1.10, "coverage_90_mean": 0.60},
    }
    assert select_best_family(comparison) is None


def test_select_best_family_handles_missing_metrics_gracefully():
    comparison = {"lightgbm": {}, "xgboost": {"mase_mean": None, "coverage_90_mean": 0.90}}
    assert select_best_family(comparison) is None

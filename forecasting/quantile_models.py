from __future__ import annotations
"""
LightGBM quantile models (CDC 5.4: 'modele champion... SHAP natif').
LightGBM doesn't support joint multi-quantile training -- each quantile
level needs its own model fit with objective='quantile', alpha=q. This is
the standard, only reliable approach (not a limitation we're working
around); the models are small and fast enough on this data scale that
training 7 of them costs nothing meaningful even on CPU.
"""

import lightgbm as lgb
import pandas as pd

QUANTILE_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

LGBM_PARAMS = dict(
    n_estimators=200,
    max_depth=4,          # shallow -- our training sets are small (hundreds of rows), deep trees would overfit
    num_leaves=15,
    learning_rate=0.05,
    min_child_samples=10,  # lowered from LightGBM's default (20) -- small-data safety valve, not a magic number
    random_state=42,       # reproductibilite -- son absence faisait varier le passage du gate d'une execution
    # a l'autre sur les memes donnees (trouve empiriquement : coverage_90 de gradient_boosting passait de
    # 0.889 a 0.861 entre deux executions identiques, changeant si l'horizon 30j etait servi ou non)
    verbosity=-1,
)


def train_quantile_models(X: pd.DataFrame, y: pd.Series,
                           quantile_levels: tuple = QUANTILE_LEVELS) -> dict:
    """Returns {quantile_level: fitted LGBMRegressor}."""
    models = {}
    for q in quantile_levels:
        model = lgb.LGBMRegressor(objective="quantile", alpha=q, **LGBM_PARAMS)
        model.fit(X, y)
        models[q] = model
    return models


def predict_quantiles(models: dict, X: pd.DataFrame) -> dict:
    """Returns {quantile_level: predictions array}."""
    return {q: model.predict(X) for q, model in models.items()}

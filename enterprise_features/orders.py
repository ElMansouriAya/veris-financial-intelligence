"""Section B — Commandes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_features.base import FeatureInputs, lag


def nombre_commandes_jour(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """B.1 — commandes VALIDÉES du jour."""
    validees = inputs.commandes[inputs.commandes["statut"] == "validee"]
    return validees.groupby("date_commande").size().reindex(dates, fill_value=0)


def panier_moyen_jour(inputs: FeatureInputs, dates: pd.DatetimeIndex, n_commandes: pd.Series) -> pd.Series:
    """B.2 — montant total contractuel moyen des commandes du jour."""
    validees = inputs.commandes[inputs.commandes["statut"] == "validee"]
    total = validees.groupby("date_commande")["montant_total_contractuel"].sum().reindex(dates, fill_value=0.0)
    return (total / n_commandes.replace(0, np.nan))


def taux_annulation_commandes_7j(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """B.3 — part de commandes annulées, fenêtre glissante 7j pleine."""
    total = inputs.commandes.groupby("date_commande").size().reindex(dates, fill_value=0)
    annulees = inputs.commandes[inputs.commandes["statut"] == "annulee"].groupby("date_commande").size().reindex(dates, fill_value=0)
    total_7j = total.rolling(7, min_periods=7).sum()
    annulees_7j = annulees.rolling(7, min_periods=7).sum()
    return annulees_7j / total_7j.replace(0, np.nan)


def croissance_commandes(n_commandes: pd.Series) -> pd.DataFrame:
    """B.4 — momentum du volume de commandes, N=7,28."""
    out = {}
    for n in [7, 28]:
        retard = lag(n_commandes, n)
        out[f"croissance_commandes_{n}j"] = (n_commandes - retard) / retard.replace(0, np.nan)
    return pd.DataFrame(out)


def delai_moyen_commande_facture(inputs: FeatureInputs, dates: pd.DatetimeIndex, fenetre_jours: int = 30) -> pd.Series:
    """B.5 — délai moyen (date_facture - date_commande), sur les
    factures ÉMISES dans les `fenetre_jours` précédant chaque jour J
    (fenêtre glissante causale -- jamais les factures futures)."""
    fc = inputs.factures.merge(inputs.commandes[["commande_id", "date_commande"]], on="commande_id")
    fc["delai"] = (fc["date_facture"] - fc["date_commande"]).dt.days
    daily_mean = fc.groupby("date_facture")["delai"].mean().reindex(dates)
    return daily_mean.rolling(fenetre_jours, min_periods=fenetre_jours).mean()


def build_order_features(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    n_commandes = nombre_commandes_jour(inputs, dates)
    out = pd.DataFrame({
        "date": dates,
        "nombre_commandes_jour": n_commandes.values,
        "panier_moyen_jour": panier_moyen_jour(inputs, dates, n_commandes).values,
        "taux_annulation_commandes_7j": taux_annulation_commandes_7j(inputs, dates).values,
        "delai_moyen_commande_facture": delai_moyen_commande_facture(inputs, dates).values,
    }).set_index("date")
    out = out.join(croissance_commandes(n_commandes))
    return out.reset_index()

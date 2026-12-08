"""
Section A — Chiffre d'Affaires (Revenu). Cash-basis (reconnu au
Paiement, pas à la Commande/Facture) -- décision actée en Session 1,
cf. bilan de l'autre session ("3 décisions actées : cash basis, 1
commande = 1 facture, prévision agrégée").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_features.base import FeatureInputs, full_date_range, rolling_full_window, lag

LAG_DAYS = [7, 14, 21, 28, 60, 90]
ROLLING_DAYS = [7, 14, 28, 90]
VARIATION_DAYS = [7, 28]


def ca_jour_encaisse(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """A.1 — somme des montant_echeance payés, groupée par
    date_paiement_reel (le jour où l'argent est VRAIMENT encaissé)."""
    payes = inputs.paiements[inputs.paiements["statut"] == "paye"]
    daily = payes.groupby("date_paiement_reel")["montant_echeance"].sum()
    return daily.reindex(dates, fill_value=0.0)


def ca_net_apres_frictions(ca_encaisse: pd.Series, inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """A.2 — CA encaissé moins les avoirs émis le même jour."""
    avoirs_jour = inputs.avoirs.groupby("date_avoir")["montant"].sum().reindex(dates, fill_value=0.0)
    return ca_encaisse - avoirs_jour


def ca_retard(ca_encaisse: pd.Series) -> pd.DataFrame:
    """A.3 — famille de lags N=7,14,21,28,60,90."""
    return pd.DataFrame({f"ca_retard_{n}j": lag(ca_encaisse, n) for n in LAG_DAYS})


def ca_moyenne_mobile(ca_encaisse: pd.Series) -> pd.DataFrame:
    """A.4 — moyennes glissantes N=7,14,28,90, fenêtre pleine exigée."""
    return pd.DataFrame({f"ca_moyenne_mobile_{n}j": rolling_full_window(ca_encaisse, n, "mean") for n in ROLLING_DAYS})


def ca_amplitude_28j(ca_encaisse: pd.Series) -> pd.DataFrame:
    """A.5 — écart-type / min / max sur 28 jours glissants."""
    return pd.DataFrame({
        "ca_std_28j": rolling_full_window(ca_encaisse, 28, "std"),
        "ca_min_28j": rolling_full_window(ca_encaisse, 28, "min"),
        "ca_max_28j": rolling_full_window(ca_encaisse, 28, "max"),
    })


def ca_variation(ca_encaisse: pd.Series) -> pd.DataFrame:
    """A.6 — momentum : (CA_t - CA_{t-N}) / CA_{t-N}."""
    out = {}
    for n in VARIATION_DAYS:
        retard = lag(ca_encaisse, n)
        out[f"ca_variation_{n}j"] = (ca_encaisse - retard) / retard.replace(0, np.nan)
    return pd.DataFrame(out)


def ca_acceleration(variation_7j: pd.Series) -> pd.Series:
    """A.7 — variation de la tendance elle-même."""
    return variation_7j - lag(variation_7j, 7)


def build_revenue_features(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    ca = ca_jour_encaisse(inputs, dates)
    ca_net = ca_net_apres_frictions(ca, inputs, dates)
    variation = ca_variation(ca)

    out = pd.DataFrame({"date": dates, "ca_jour_encaisse": ca.values, "ca_net_apres_frictions": ca_net.values})
    out = out.set_index("date")
    out = out.join(ca_retard(ca)).join(ca_moyenne_mobile(ca)).join(ca_amplitude_28j(ca)).join(variation)
    out["ca_acceleration"] = ca_acceleration(variation["ca_variation_7j"]).values
    return out.reset_index()

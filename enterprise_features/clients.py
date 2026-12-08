"""Section E — Clients."""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_features.base import FeatureInputs


def nombre_nouveaux_clients_jour(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """E.1"""
    return inputs.clients.groupby("date_acquisition").size().reindex(dates, fill_value=0)


def taux_attrition_mensuel(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """E.2 — approximé ici via l'ABSENCE de commande sur les 60 derniers
    jours comme proxy d'inactivité (le schéma Entreprise n'a pas de
    champ Client.actif explicite comme dim_client du schéma clean.*) --
    approximation à documenter, pas un vrai champ de désabonnement."""
    dern_commande = inputs.commandes.groupby("client_id")["date_commande"].max()
    out = pd.Series(index=dates, dtype=float)
    mensuel = pd.date_range(dates.min(), dates.max(), freq="MS")
    for d in mensuel:
        actifs_debut_mois = inputs.clients[inputs.clients["date_acquisition"] < d]["client_id"]
        if len(actifs_debut_mois) == 0:
            continue
        derniere = dern_commande.reindex(actifs_debut_mois)
        inactifs = (derniere.isna()) | (derniere < d - pd.Timedelta(days=60))
        out.loc[d] = inactifs.mean()
    return out.reindex(dates).ffill()


def valeur_vie_client_moyenne(inputs: FeatureInputs) -> float:
    """E.3 — CA total encaissé / nombre de clients (segment unique dans
    cette version, cf. limite documentée dans enterprise_generator/README.md)."""
    paye = inputs.paiements[inputs.paiements["statut"] == "paye"]
    facture_client = inputs.factures.merge(inputs.commandes[["commande_id", "client_id"]], on="commande_id")
    ca_par_client = paye.merge(facture_client[["facture_id", "client_id"]], on="facture_id").groupby("client_id")["montant_echeance"].sum()
    return float(ca_par_client.reindex(inputs.clients["client_id"]).fillna(0).mean())


def repartition_segments_clients(inputs: FeatureInputs) -> pd.Series:
    """E.4"""
    return (inputs.clients["segment"].value_counts(normalize=True) if "segment" in inputs.clients.columns
            else pd.Series(dtype=float))


def taux_clients_b2b_vs_b2c(inputs: FeatureInputs) -> float:
    """E.5 — part du CA provenant de clients type_client = 'B2B'."""
    paye = inputs.paiements[inputs.paiements["statut"] == "paye"]
    fc = inputs.factures.merge(inputs.commandes[["commande_id", "client_id"]], on="commande_id")
    ca_client = paye.merge(fc[["facture_id", "client_id"]], on="facture_id").merge(
        inputs.clients[["client_id", "type_client"]], on="client_id"
    )
    total = ca_client["montant_echeance"].sum()
    b2b = ca_client.loc[ca_client["type_client"] == "B2B", "montant_echeance"].sum()
    return float(b2b / total) if total else float("nan")


def concentration_clients_top10(inputs: FeatureInputs) -> float:
    """E.6"""
    paye = inputs.paiements[inputs.paiements["statut"] == "paye"]
    fc = inputs.factures.merge(inputs.commandes[["commande_id", "client_id"]], on="commande_id")
    ca_client = paye.merge(fc[["facture_id", "client_id"]], on="facture_id").groupby("client_id")["montant_echeance"].sum()
    total = ca_client.sum()
    return float(ca_client.nlargest(10).sum() / total) if total else float("nan")


def build_client_features(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    daily = pd.DataFrame({
        "date": dates,
        "nombre_nouveaux_clients_jour": nombre_nouveaux_clients_jour(inputs, dates).values,
        "taux_attrition_mensuel": taux_attrition_mensuel(inputs, dates).values,
    })
    summary = {
        "valeur_vie_client_moyenne": valeur_vie_client_moyenne(inputs),
        "taux_clients_b2b_vs_b2c": taux_clients_b2b_vs_b2c(inputs),
        "concentration_clients_top10": concentration_clients_top10(inputs),
        "repartition_segments_clients": repartition_segments_clients(inputs),
    }
    return daily, summary

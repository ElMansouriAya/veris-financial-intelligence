"""Section G — Géographie (version corrigée : géographie plate via
Filiale, pas de hiérarchie à 4 niveaux, cf. Partie2_Corrections_D_G.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_features.base import FeatureInputs


def ca_par_filiale(inputs: FeatureInputs, fenetre_jours: int = 30) -> pd.DataFrame:
    """G.1 — CA encaissé agrégé par filiale (puis par pays/région/ville
    au choix, via un simple regroupement supplémentaire côté appelant)."""
    paye = inputs.paiements[inputs.paiements["statut"] == "paye"]
    fc = inputs.factures.merge(inputs.commandes[["commande_id", "filiale_id", "date_commande"]], on="commande_id")
    recent = fc[fc["date_commande"] >= fc["date_commande"].max() - pd.Timedelta(days=fenetre_jours)]
    ca = paye.merge(recent[["facture_id", "filiale_id"]], on="facture_id").groupby("filiale_id")["montant_echeance"].sum()
    return inputs.filiales.set_index("filiale_id")[["pays", "region", "ville"]].join(ca.rename("ca")).fillna({"ca": 0.0})


def part_ca_region(ca_filiale: pd.DataFrame) -> pd.DataFrame:
    """G.2 — part de chaque filiale dans sa région, part de chaque
    région dans son pays -- deux GROUP BY indépendants, pas une
    remontée d'arbre (pas de hiérarchie réelle en base)."""
    out = ca_filiale.copy()
    out["part_ca_region"] = out["ca"] / out.groupby("region")["ca"].transform("sum").replace(0, np.nan)
    ca_region = out.groupby("region")["ca"].sum()
    ca_pays = out.groupby("pays")["ca"].sum()
    part_region_dans_pays = ca_region / out.groupby("region")["pays"].first().map(ca_pays)
    out = out.join(part_region_dans_pays.rename("part_region_dans_pays"), on="region")
    return out


def divergence_momentum_filiale(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """G.3 — momentum 28j de chaque filiale moins momentum 28j de
    l'ensemble de l'entreprise (un seul niveau de comparaison, pas de
    hiérarchie intermédiaire)."""
    paye = inputs.paiements[inputs.paiements["statut"] == "paye"]
    fc = inputs.factures.merge(inputs.commandes[["commande_id", "filiale_id"]], on="commande_id")
    daily_par_filiale = paye.merge(fc[["facture_id", "filiale_id"]], on="facture_id").groupby(
        ["date_paiement_reel", "filiale_id"]
    )["montant_echeance"].sum().unstack(fill_value=0).reindex(dates, fill_value=0)

    momentum_filiale = (daily_par_filiale.rolling(28, min_periods=28).sum()
                         / daily_par_filiale.rolling(28, min_periods=28).sum().shift(28) - 1)
    total = daily_par_filiale.sum(axis=1)
    momentum_global = total.rolling(28, min_periods=28).sum() / total.rolling(28, min_periods=28).sum().shift(28) - 1
    return momentum_filiale.sub(momentum_global, axis=0)


def concentration_geographique(ca_filiale: pd.DataFrame, par: str = "filiale") -> float:
    """G.4 — indice de Herfindahl, par filiale ou par région."""
    if par == "region":
        part = ca_filiale.groupby("region")["ca"].sum()
    else:
        part = ca_filiale["ca"]
    part = part / part.sum()
    return float((part ** 2).sum())

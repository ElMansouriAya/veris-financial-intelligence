"""Section D — Produits & Services (version corrigée : Produit et
Service restent séparés, cf. Partie2_Corrections_D_G.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_features.base import FeatureInputs


def part_ca_categorie(inputs: FeatureInputs, fenetre_jours: int = 30) -> pd.DataFrame:
    """D.1 — part du CA (montant_ligne, proxy du CA encaissé au niveau
    ligne) par catégorie, produits et services confondus."""
    lc = inputs.lignes_commande.merge(inputs.commandes[["commande_id", "date_commande"]], on="commande_id")
    lc = lc[lc["date_commande"] >= lc["date_commande"].max() - pd.Timedelta(days=fenetre_jours)]

    cat_produit = inputs.produits.set_index("produit_id")["categorie"]
    cat_service = inputs.services.set_index("service_id")["categorie"]
    lc["categorie"] = np.where(
        lc["type_offre"] == "produit", lc["offre_id"].map(cat_produit), lc["offre_id"].map(cat_service)
    )
    par_cat = lc.groupby("categorie")["montant_ligne"].sum()
    return (par_cat / par_cat.sum()).rename("part_ca").reset_index()


def marge_moyenne_ponderee(inputs: FeatureInputs) -> float:
    """D.2 — marge pondérée par quantité vendue, formule différente
    produit (prix_unitaire/cout_unitaire) vs service (prix_engagement/
    cout_unitaire)."""
    lc = inputs.lignes_commande
    produits = inputs.produits.set_index("produit_id")
    services = inputs.services.set_index("service_id")

    lp = lc[lc["type_offre"] == "produit"].join(produits[["prix_unitaire", "cout_unitaire"]], on="offre_id")
    marge_p = (lp["prix_unitaire"] - lp["cout_unitaire"]) / lp["prix_unitaire"].replace(0, np.nan)

    ls = lc[lc["type_offre"] == "service"].join(services[["prix_engagement", "cout_unitaire"]], on="offre_id")
    marge_s = (ls["prix_engagement"] - ls["cout_unitaire"]) / ls["prix_engagement"].replace(0, np.nan)

    marges = pd.concat([marge_p, marge_s])
    poids = pd.concat([lp["quantite"], ls["quantite"]])
    if poids.sum() == 0:
        return float("nan")
    return float(np.average(marges.fillna(0), weights=poids))


def taux_retour_par_produit(inputs: FeatureInputs) -> pd.Series:
    """D.3 — RENOMMÉE (v. Taux_Retour_Par_Offre) : ne s'applique QU'aux
    produits, Retour.offre_id ne référence que dim_produit.produit_id
    dans le DDL."""
    vendu = inputs.lignes_commande[inputs.lignes_commande["type_offre"] == "produit"].groupby("offre_id")["quantite"].sum()
    if inputs.retours.empty or "offre_id" not in inputs.retours.columns:
        return pd.Series(0.0, index=vendu.index, name="taux_retour")
    retourne = inputs.retours.groupby("offre_id")["quantite"].sum()
    return (retourne / vendu.replace(0, np.nan)).fillna(0).rename("taux_retour")


def concentration_catalogue(inputs: FeatureInputs) -> float:
    """D.4 — indice de Herfindahl sur la répartition du CA par offre
    individuelle (produits et services confondus)."""
    par_offre = inputs.lignes_commande.groupby("offre_id")["montant_ligne"].sum()
    part = par_offre / par_offre.sum()
    return float((part ** 2).sum())


def taux_recurrence_revenu(inputs: FeatureInputs) -> float:
    """D.5 — part du CA provenant des lignes de service récurrent
    (Service.recurrent = true). N'existe que sur Service."""
    services_recurrents = set(inputs.services.loc[inputs.services["recurrent"], "service_id"])
    lc = inputs.lignes_commande
    ca_recurrent = lc[(lc["type_offre"] == "service") & (lc["offre_id"].isin(services_recurrents))]["montant_ligne"].sum()
    ca_total = lc["montant_ligne"].sum()
    return float(ca_recurrent / ca_total) if ca_total else float("nan")


def build_product_features_summary(inputs: FeatureInputs) -> dict:
    """D est de fréquence hebdomadaire et largement non-journalière par
    nature (répartition catalogue) -- retourné en résumé plutôt qu'une
    série temporelle par ligne, contrairement à A/B/C."""
    return {
        "part_ca_categorie": part_ca_categorie(inputs),
        "marge_moyenne_ponderee": marge_moyenne_ponderee(inputs),
        "taux_retour_par_produit": taux_retour_par_produit(inputs),
        "concentration_catalogue": concentration_catalogue(inputs),
        "taux_recurrence_revenu": taux_recurrence_revenu(inputs),
    }

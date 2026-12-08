"""
Vérifications d'intégrité référentielle et des contraintes structurelles
du §12 de 03_Business_Scenario_Rules_v3_Session3.md -- en particulier
celles que le DDL NE VÉRIFIE PAS lui-même (renvoyées à la "Session 4",
cf. migration) : Avoir.montant <= Facture.montant_ttc (cumulé),
Retour.quantite <= quantité vendue, cohérence des dates.

Chaque fonction retourne une liste de messages d'erreur (vide = OK),
pour que les tests puissent afficher précisément ce qui casse plutôt
qu'un simple True/False.
"""
from __future__ import annotations

import pandas as pd

from enterprise_generator.engine import EnterpriseDataset


def check_referential_integrity(ds: EnterpriseDataset) -> list[str]:
    errors = []

    client_ids = set(ds.clients["client_id"])
    filiale_ids = set(ds.filiales["filiale_id"])
    canal_ids = set(ds.canaux["canal_id"])
    commande_ids = set(ds.commandes["commande_id"])
    facture_ids = set(ds.factures["facture_id"])
    produit_ids = set(ds.produits["produit_id"])
    service_ids = set(ds.services["service_id"])

    if not set(ds.commandes["client_id"]).issubset(client_ids):
        errors.append("Commande.client_id : références orphelines vers Client")
    if not set(ds.commandes["filiale_id"]).issubset(filiale_ids):
        errors.append("Commande.filiale_id : références orphelines vers Filiale")
    if not set(ds.commandes["canal_id"]).issubset(canal_ids):
        errors.append("Commande.canal_id : références orphelines vers Canal")
    if not set(ds.lignes_commande["commande_id"]).issubset(commande_ids):
        errors.append("Ligne_Commande.commande_id : références orphelines vers Commande")
    if not set(ds.factures["commande_id"]).issubset(commande_ids):
        errors.append("Facture.commande_id : références orphelines vers Commande")
    if not set(ds.paiements["facture_id"]).issubset(facture_ids):
        errors.append("Paiement.facture_id : références orphelines vers Facture")

    offre_produits = set(ds.lignes_commande.loc[ds.lignes_commande["type_offre"] == "produit", "offre_id"])
    offre_services = set(ds.lignes_commande.loc[ds.lignes_commande["type_offre"] == "service", "offre_id"])
    if not offre_produits.issubset(produit_ids):
        errors.append("Ligne_Commande.offre_id (produit) : références orphelines vers Produit")
    if not offre_services.issubset(service_ids):
        errors.append("Ligne_Commande.offre_id (service) : références orphelines vers Service")

    if len(ds.retours) and not set(ds.retours["offre_id"]).issubset(produit_ids):
        errors.append("Retour.offre_id : doit référencer exclusivement dim_produit.produit_id (cf. DDL)")

    return errors


def check_structural_constraints(ds: EnterpriseDataset) -> list[str]:
    """§12 -- constraintes que le DDL ne vérifie pas lui-même (pas de
    CHECK inter-tables, renvoyées à la Session 4)."""
    errors = []

    # Une commande validée -> exactement une facture ; une commande
    # annulée -> aucune facture.
    validees = set(ds.commandes.loc[ds.commandes["statut"] == "validee", "commande_id"])
    annulees = set(ds.commandes.loc[ds.commandes["statut"] == "annulee", "commande_id"])
    facture_par_commande = ds.factures["commande_id"].value_counts()
    if not set(ds.factures["commande_id"]).issubset(validees):
        errors.append("Une Facture existe pour une Commande non 'validee'")
    if (facture_par_commande > 1).any():
        errors.append("Une Commande a plus d'une Facture (doit être 1:1)")
    if validees - set(ds.factures["commande_id"]):
        errors.append("Une Commande 'validee' n'a aucune Facture")

    # Avoir.montant cumulé <= Facture.montant_ttc
    if len(ds.avoirs):
        cumul = ds.avoirs.groupby("facture_id")["montant"].sum()
        montant_facture = ds.factures.set_index("facture_id")["montant_ttc"]
        depasse = cumul[cumul > montant_facture.reindex(cumul.index) + 0.01]
        if len(depasse):
            errors.append(f"Avoir(s) cumulé(s) > Facture.montant_ttc pour {len(depasse)} facture(s)")

    # Retour.quantite <= quantité vendue sur la ligne d'origine
    if len(ds.retours):
        vendue = ds.lignes_commande.set_index("offre_id")["quantite"]
        # Rapprochement approximatif par commande+offre (une ligne par retour ici)
        merged = ds.retours.merge(
            ds.lignes_commande[["commande_id", "offre_id", "quantite"]],
            on=["commande_id", "offre_id"], suffixes=("_retour", "_vendue"),
        )
        depasse = merged[merged["quantite_retour"] > merged["quantite_vendue"]]
        if len(depasse):
            errors.append(f"{len(depasse)} Retour(s) avec quantite > quantité vendue")

    # SAV : statut='resolu' <=> date_resolution renseignée
    if len(ds.sav):
        incoherent = ds.sav[
            (ds.sav["statut"] == "resolu") & ds.sav["date_resolution"].isna()
            | (ds.sav["statut"] != "resolu") & ds.sav["date_resolution"].notna()
        ]
        if len(incoherent):
            errors.append(f"{len(incoherent)} ligne(s) SAV avec statut/date_resolution incohérents")

    # Paiement : somme des montant_echeance d'une facture == montant_ttc (au centime près)
    if len(ds.paiements):
        cumul_paiement = ds.paiements.groupby("facture_id")["montant_echeance"].sum()
        montant_facture = ds.factures.set_index("facture_id")["montant_ttc"]
        ecart = (cumul_paiement - montant_facture.reindex(cumul_paiement.index)).abs()
        if (ecart > 0.02).any():
            errors.append(f"{(ecart > 0.02).sum()} Facture(s) où la somme des échéances != montant_ttc")

    # Chronologie : Commande -> Facture -> Paiement
    fc = ds.factures.merge(ds.commandes[["commande_id", "date_commande"]], on="commande_id")
    if (pd.to_datetime(fc["date_facture"]) < pd.to_datetime(fc["date_commande"])).any():
        errors.append("Une Facture est antérieure à sa Commande")

    return errors


def check_scenario_calibration(ds: EnterpriseDataset, scenario_params, tolerance: float = 0.35) -> list[str]:
    """Vérifie que les proportions générées sont dans la bonne zone par
    rapport aux cibles du scénario -- tolérance large car il s'agit d'un
    échantillon fini, pas d'une vérité exacte."""
    errors = []
    n = len(ds.commandes)
    if n == 0:
        return ["Aucune commande générée"]

    taux_annulation_reel = (ds.commandes["statut"] == "annulee").mean()
    cible = scenario_params.commande_statut["annulee"]
    if abs(taux_annulation_reel - cible) > max(cible * tolerance, 0.01):
        errors.append(f"Taux d'annulation généré {taux_annulation_reel:.3f} loin de la cible {cible:.3f}")

    if len(ds.paiements):
        tranches_reel = (ds.paiements.groupby("facture_id")["numero_tranche"].max() > 1).mean()
        cible_tranches = scenario_params.paiement_mode["tranches"]
        if abs(tranches_reel - cible_tranches) > max(cible_tranches * tolerance, 0.05):
            errors.append(f"Part de factures en tranches {tranches_reel:.3f} loin de la cible {cible_tranches:.3f}")

    if len(ds.incidents_livraison):
        incident_reel = len(ds.incidents_livraison) / (ds.commandes["statut"] == "validee").sum()
        cible_incident = scenario_params.incident_frequence
        if abs(incident_reel - cible_incident) > max(cible_incident * tolerance, 0.02):
            errors.append(f"Fréquence d'incident {incident_reel:.3f} loin de la cible {cible_incident:.3f}")

    return errors


def full_report(ds: EnterpriseDataset, scenario_params) -> dict[str, list[str]]:
    return {
        "integrite_referentielle": check_referential_integrity(ds),
        "contraintes_structurelles_§12": check_structural_constraints(ds),
        "calibration_scenario": check_scenario_calibration(ds, scenario_params),
    }

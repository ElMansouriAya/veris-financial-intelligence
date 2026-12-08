"""
Génération de la chaîne transactionnelle : Commande -> Ligne_Commande ->
Facture -> Paiement, plus Incident_Livraison / SAV / Retour / Avoir.

Chaque commande est générée à partir d'un client actif (issu des
cohortes déjà simulées par synthetic/customers.py, réutilisées telles
quelles par engine.py) et d'un jour donné, avec une intensité modulée
par le signal macro (régime + saisonnalité, réutilisés de synthetic/ —
voir engine.py). Toutes les proportions (annulation, mode de paiement,
incident, SAV, retour, avoir) viennent de EnterpriseProfile.scenario_params.

IMPORTANT (cf. brief §5.1) : aucune fonction ici ne lit de signal macro
directement -- seule l'INTENSITÉ du nombre de commandes par jour en
dépend (déjà résolue en amont dans engine.py sous forme d'un simple
np.ndarray de comptes). Le contenu de chaque transaction individuelle
(montant, statut, retard...) ne dépend que du scénario, jamais du macro
en direct -- cohérent avec macro/sentiment restant des témoins
non-causaux (Phase 7).
"""
from __future__ import annotations

import uuid
from datetime import timedelta

import numpy as np
import pandas as pd

from enterprise_generator.config import ScenarioParams


def _uuid4(rng: np.random.Generator) -> str:
    return str(uuid.UUID(bytes=rng.bytes(16), version=4))


def _choice_weighted(rng: np.random.Generator, options: dict[str, float], size: int) -> np.ndarray:
    keys = list(options.keys())
    probs = np.array(list(options.values()))
    probs = probs / probs.sum()  # garde-fou anti dérive d'arrondi
    return rng.choice(keys, size=size, p=probs)


def generate_commandes(
    dates_par_commande: pd.DatetimeIndex,
    client_ids: np.ndarray,
    filiale_ids: np.ndarray,
    canal_ids: np.ndarray,
    scenario: ScenarioParams,
    panier_base: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Table `Commande`. Une ligne par commande, statut selon
    scenario.commande_statut. `panier_base` vient directement de
    profile.segment_valeur_moyenne_commande (déjà adapté au type
    d'entreprise, cf. config.py::_STRUCTURAL_DEFAULTS) -- pas recalculé
    à partir de ca_mensuel_base, pour éviter un double ajustement
    incohérent entre profils à volume de commandes très différent
    (ex. SaaS : peu de commandes, panier élevé)."""
    n = len(dates_par_commande)
    montants = rng.lognormal(mean=np.log(max(panier_base, 1.0) * scenario.panier_moyen_mult), sigma=0.6, size=n)
    statuts = _choice_weighted(rng, scenario.commande_statut, n)

    return pd.DataFrame({
        "commande_id": [_uuid4(rng) for _ in range(n)],
        "client_id": client_ids,
        "filiale_id": filiale_ids,
        "canal_id": canal_ids,
        "date_commande": dates_par_commande.date,
        "montant_total_contractuel": montants.round(2),
        "statut": statuts,
    })


def generate_lignes_commande(
    commandes: pd.DataFrame,
    produits: pd.DataFrame,
    services: pd.DataFrame,
    scenario: ScenarioParams,
    rng: np.random.Generator,
    part_lignes_produit: float = 0.90,
) -> pd.DataFrame:
    """Table `Ligne_Commande`. Nombre de lignes par commande tiré d'une
    Poisson(scenario.lignes_par_commande_moyenne - 1) + 1 (au moins 1
    ligne). `part_lignes_produit` est un paramètre de PROFIL (cf.
    config.py::_STRUCTURAL_DEFAULTS), pas de scénario : un profil SaaS
    (part_lignes_produit=0.0) ne génère structurellement aucune ligne
    de type produit, un profil retail en génère ~90%."""
    rows = []
    lam = max(scenario.lignes_par_commande_moyenne - 1, 0.01)
    n_lignes = rng.poisson(lam, size=len(commandes)) + 1

    produits_ids = produits["produit_id"].to_numpy()
    produits_prix = produits["prix_unitaire"].to_numpy()
    services_ids = services["service_id"].to_numpy()
    services_prix = services["prix_engagement"].to_numpy()

    for (_, commande), n_l in zip(commandes.iterrows(), n_lignes):
        # Répartit le montant_total_contractuel de la commande sur n_l lignes.
        # Un même offre_id ne doit JAMAIS apparaître deux fois dans la même
        # commande : Retour.offre_id (DDL) n'a pas de ligne_commande_id pour
        # distinguer deux lignes du même produit -- un doublon rendrait tout
        # retour ultérieur ambigu entre les deux lignes. On échantillonne
        # donc sans remise au sein d'une commande (tirage vectorisé, pas de
        # DataFrame.sample() par ligne -- coûteux en boucle Python).
        n_l = min(n_l, max(len(produits_ids) + len(services_ids), 1))
        parts = rng.dirichlet(np.ones(n_l))
        idx_produits_dispo = list(range(len(produits_ids)))
        idx_services_dispo = list(range(len(services_ids)))
        rng.shuffle(idx_produits_dispo)
        rng.shuffle(idx_services_dispo)
        is_produit_draws = rng.random(n_l) < part_lignes_produit

        pi = si = 0
        for part, veut_produit in zip(parts, is_produit_draws):
            is_produit = veut_produit
            if is_produit and pi >= len(idx_produits_dispo):
                is_produit = False
            if not is_produit and si >= len(idx_services_dispo):
                is_produit = True
            if is_produit and pi >= len(idx_produits_dispo):
                break  # catalogue entier épuisé (cas extrême, petits catalogues de test)

            if is_produit:
                idx = idx_produits_dispo[pi]; pi += 1
                offre_id, prix_unitaire = produits_ids[idx], produits_prix[idx]
            else:
                idx = idx_services_dispo[si]; si += 1
                offre_id, prix_unitaire = services_ids[idx], services_prix[idx]

            montant_ligne = round(commande["montant_total_contractuel"] * part, 2)
            quantite = max(1, int(round(montant_ligne / max(prix_unitaire, 1.0))))
            rows.append({
                "ligne_commande_id": _uuid4(rng),
                "commande_id": commande["commande_id"],
                "offre_id": offre_id,
                "type_offre": "produit" if is_produit else "service",
                "quantite": quantite,
                "prix_unitaire_facture": prix_unitaire,
                "montant_ligne": montant_ligne,
            })
    return pd.DataFrame(rows)


def generate_factures(commandes: pd.DataFrame, scenario: ScenarioParams, rng: np.random.Generator) -> pd.DataFrame:
    """Table `Facture`. Contrainte structurelle (cf. §12) : UNE facture
    par commande VALIDÉE, AUCUNE pour une commande annulée."""
    validees = commandes[commandes["statut"] == "validee"].copy()
    n = len(validees)
    taux_tva = 0.20
    montant_ht = (validees["montant_total_contractuel"] / (1 + taux_tva)).round(2)
    montant_ttc = validees["montant_total_contractuel"].round(2)
    statuts = _choice_weighted(rng, scenario.facture_statut, n)
    date_facture = pd.to_datetime(validees["date_commande"]) + pd.to_timedelta(
        rng.integers(0, 4, size=n), unit="D"
    )

    return pd.DataFrame({
        "facture_id": [_uuid4(rng) for _ in range(n)],
        "commande_id": validees["commande_id"].values,
        "date_facture": date_facture.dt.date,
        "montant_ht": montant_ht.values,
        "taux_tva": taux_tva,
        "montant_ttc": montant_ttc.values,
        "statut": statuts,
    })


def generate_paiements(factures: pd.DataFrame, scenario: ScenarioParams, rng: np.random.Generator) -> pd.DataFrame:
    """Table `Paiement`. Une facture peut avoir PLUSIEURS paiements si
    mode_paiement = 'tranches' (numero_tranche > 1) -- la somme des
    montant_echeance d'une facture doit égaler montant_ttc (contrainte
    §12, vérifiée par validate.py, pas par un CHECK SQL)."""
    rows = []
    modes = _choice_weighted(rng, scenario.paiement_mode, len(factures))

    for (_, facture), mode in zip(factures.iterrows(), modes):
        if mode == "tranches":
            n_tranches = int(np.clip(
                rng.poisson(scenario.paiement_tranches_moyenne), 2, scenario.paiement_tranches_max
            ))
        else:
            n_tranches = 1

        parts = np.full(n_tranches, 1.0 / n_tranches)
        # ajuste la dernière part pour que la somme tombe pile sur montant_ttc au centime près
        montants = np.round(facture["montant_ttc"] * parts, 2)
        montants[-1] = round(facture["montant_ttc"] - montants[:-1].sum(), 2)

        date_facture = pd.Timestamp(facture["date_facture"])
        statuts_tranche = _choice_weighted(rng, scenario.paiement_statut, n_tranches)

        for i, (montant, statut) in enumerate(zip(montants, statuts_tranche), start=1):
            date_echeance = date_facture + timedelta(days=30 * i if mode == "tranches" else (0 if mode == "direct" else 15))
            date_paiement_reel = None
            if statut == "paye":
                retard_j = int(rng.integers(-2, 3))
                date_paiement_reel = (date_echeance + timedelta(days=max(retard_j, 0))).date()
            elif statut == "en_retard":
                retard_j = int(rng.integers(6, 25))
                date_paiement_reel = (date_echeance + timedelta(days=retard_j)).date()
            # statut == 'defaut' ou 'planifie' -> date_paiement_reel reste None

            rows.append({
                "paiement_id": _uuid4(rng),
                "facture_id": facture["facture_id"],
                "mode_paiement": mode,
                "numero_tranche": i,
                "montant_echeance": montant,
                "date_echeance": date_echeance.date(),
                "date_paiement_reel": date_paiement_reel,
                "statut": statut,
            })
    return pd.DataFrame(rows)


def generate_incidents_livraison(commandes: pd.DataFrame, scenario: ScenarioParams, rng: np.random.Generator) -> pd.DataFrame:
    """Table `Incident_Livraison`. Fréquence calibrée [Calibré Olist —
    recalculé] : 7,1% en réaliste (cf. §6)."""
    livrees = commandes[commandes["statut"] == "validee"]
    mask = rng.random(len(livrees)) < scenario.incident_frequence
    concernees = livrees[mask]
    n = len(concernees)
    if n == 0:
        return pd.DataFrame(columns=[
            "incident_id", "commande_id", "date_incident", "type_incident",
            "delai_impact_jours", "resolu",
        ])

    types = _choice_weighted(rng, scenario.incident_type_repartition, n)
    delais = np.clip(rng.poisson(scenario.incident_delai_impact_jours, size=n), 1, None)
    resolu = rng.random(n) < scenario.incident_resolu_taux
    date_incident = pd.to_datetime(concernees["date_commande"]) + pd.to_timedelta(
        rng.integers(1, 10, size=n), unit="D"
    )

    return pd.DataFrame({
        "incident_id": [_uuid4(rng) for _ in range(n)],
        "commande_id": concernees["commande_id"].values,
        "date_incident": date_incident.dt.date,
        "type_incident": types,
        "delai_impact_jours": delais,
        "resolu": resolu,
    })


def generate_sav(commandes: pd.DataFrame, scenario: ScenarioParams, rng: np.random.Generator) -> pd.DataFrame:
    """Table `SAV`. §12 : si statut='resolu' alors date_resolution
    renseignée, sinon NULL -- imposé ici, pas seulement souhaité."""
    validees = commandes[commandes["statut"] == "validee"]
    mask = rng.random(len(validees)) < scenario.sav_frequence
    concernees = validees[mask]
    n = len(concernees)
    if n == 0:
        return pd.DataFrame(columns=[
            "sav_id", "commande_id", "client_id", "date_ouverture", "date_resolution",
            "type_intervention", "cout_interne", "statut",
        ])

    types = ["remboursement_partiel", "echange", "reparation", "information"]
    statuts = _choice_weighted(rng, scenario.sav_statut, n)
    date_ouverture = pd.to_datetime(concernees["date_commande"]) + pd.to_timedelta(
        rng.integers(2, 20, size=n), unit="D"
    )
    delai_resolution = np.clip(rng.poisson(scenario.sav_delai_resolution_jours, size=n), 1, None)
    date_resolution = [
        (do + timedelta(days=int(d))).date() if s == "resolu" else None
        for do, d, s in zip(date_ouverture, delai_resolution, statuts)
    ]
    cout = np.clip(rng.normal(scenario.sav_cout_interne_moyen, scenario.sav_cout_interne_moyen * 0.4, size=n), 1, None)

    return pd.DataFrame({
        "sav_id": [_uuid4(rng) for _ in range(n)],
        "commande_id": concernees["commande_id"].values,
        "client_id": concernees["client_id"].values,
        "date_ouverture": date_ouverture.dt.date,
        "date_resolution": date_resolution,
        "type_intervention": rng.choice(types, size=n),
        "cout_interne": cout.round(2),
        "statut": statuts,
    })


def generate_retours_et_avoirs(
    lignes_commande: pd.DataFrame,
    factures: pd.DataFrame,
    scenario: ScenarioParams,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables `Retour` et `Avoir`.

    Contraintes §12 respectées PAR CONSTRUCTION (pas de CHECK SQL,
    cf. brief §5.3) :
    - Retour.offre_id ne référence que des lignes type_offre='produit'
      (le DDL ne permet un Retour que sur dim_produit.produit_id).
    - Retour.quantite <= quantité vendue sur la ligne.
    - Avoir.montant <= Facture.montant_ttc correspondant (on plafonne
      explicitement, jamais un simple pourcentage non borné).
    """
    lignes_produit = lignes_commande[lignes_commande["type_offre"] == "produit"]
    mask = rng.random(len(lignes_produit)) < scenario.retour_frequence
    concernees = lignes_produit[mask].copy()

    retours_rows = []
    avoirs_rows = []
    commande_to_facture = factures.set_index("commande_id")["facture_id"].to_dict()
    facture_montant = factures.set_index("facture_id")["montant_ttc"].to_dict()
    facture_deja_avoir = {}  # cumul des avoirs déjà émis par facture, pour respecter le plafond

    motifs_retour = list(scenario.retour_motif.keys())
    for _, ligne in concernees.iterrows():
        facture_id = commande_to_facture.get(ligne["commande_id"])
        if facture_id is None:
            continue  # commande annulée -> pas de facture -> pas de retour possible

        qte_retournee = int(rng.integers(1, ligne["quantite"] + 1))  # jamais > quantité vendue
        motif = rng.choice(motifs_retour, p=list(scenario.retour_motif.values()))
        retour_id = _uuid4(rng)

        avoir_id = None
        if rng.random() < 0.85:  # la plupart des retours donnent lieu à un avoir
            plafond_restant = facture_montant[facture_id] - facture_deja_avoir.get(facture_id, 0.0)
            if plafond_restant > 0.01:
                montant_avoir = round(
                    min(plafond_restant, ligne["montant_ligne"] * (qte_retournee / ligne["quantite"])), 2
                )
                facture_deja_avoir[facture_id] = facture_deja_avoir.get(facture_id, 0.0) + montant_avoir
                avoir_id = _uuid4(rng)
                avoirs_rows.append({
                    "avoir_id": avoir_id,
                    "facture_id": facture_id,
                    "date_avoir": pd.Timestamp.now().date(),
                    "montant": montant_avoir,
                    "motif": "retour",
                })

        retours_rows.append({
            "retour_id": retour_id,
            "commande_id": ligne["commande_id"],
            "offre_id": ligne["offre_id"],
            "quantite": qte_retournee,
            "date_retour": pd.Timestamp.now().date(),
            "motif": motif,
            "avoir_id": avoir_id,
        })

    # Avoirs additionnels hors-retour (geste_commercial / erreur_facturation),
    # bornés par facture comme ci-dessus.
    n_extra = int(len(factures) * scenario.avoir_frequence * 0.4)
    autres_motifs = [m for m in scenario.avoir_motif if m != "retour"]
    if n_extra > 0 and autres_motifs:
        poids = np.array([scenario.avoir_motif[m] for m in autres_motifs])
        poids = poids / poids.sum()
        cible_factures = factures.sample(n=min(n_extra, len(factures)), random_state=int(rng.integers(0, 2**31)))
        for _, facture in cible_factures.iterrows():
            plafond_restant = facture["montant_ttc"] - facture_deja_avoir.get(facture["facture_id"], 0.0)
            if plafond_restant <= 0.01:
                continue
            montant = round(min(plafond_restant, facture["montant_ttc"] * rng.uniform(0.05, 0.3)), 2)
            facture_deja_avoir[facture["facture_id"]] = facture_deja_avoir.get(facture["facture_id"], 0.0) + montant
            avoirs_rows.append({
                "avoir_id": _uuid4(rng),
                "facture_id": facture["facture_id"],
                "date_avoir": pd.Timestamp.now().date(),
                "montant": montant,
                "motif": rng.choice(autres_motifs, p=poids),
            })

    retours_cols = ["retour_id", "commande_id", "offre_id", "quantite", "date_retour", "motif", "avoir_id"]
    avoirs_cols = ["avoir_id", "facture_id", "date_avoir", "montant", "motif"]
    retours_df = pd.DataFrame(retours_rows, columns=retours_cols) if not retours_rows else pd.DataFrame(retours_rows)
    avoirs_df = pd.DataFrame(avoirs_rows, columns=avoirs_cols) if not avoirs_rows else pd.DataFrame(avoirs_rows)
    return retours_df, avoirs_df

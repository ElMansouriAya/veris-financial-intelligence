"""
Orchestrateur du générateur du schéma Entreprise (Session 3).

Réutilise synthetic/regimes.py et synthetic/seasonality.py TELS QUELS
pour produire le signal macro (régime + saisonnalité) qui module
l'INTENSITÉ du nombre de commandes par jour -- comme demandé par le
brief (§4 : "réutilisant régime/saisonnalité/marketing comme générateurs
de paramètres plutôt que formule directe du CA").

Décision de portée assumée (à documenter/discuter si contestée) :
03_Business_Scenario_Rules_v3_Session3.md ne définit PAS de biais de
régime par scénario (contrairement à l'ancien regles_metiers_v2.md pour
le schéma clean.*) -- son périmètre est uniquement les champs
transactionnels (Commande, Paiement, Incident, SAV, Retour, Avoir).
Le mécanisme de régime est donc réutilisé À L'IDENTIQUE quel que soit le
scénario ; seules les probabilités de génération des entités varient.
Si l'équipe veut aussi biaiser le régime par scénario, il faut d'abord
étendre 03_Business_Scenario_Rules_v3_Session3.md (ne pas improviser ici).

"macro" au sens du témoin non-causal (Phase 7, clean.ext_macro / FRED)
N'INTERVIENT PAS ici -- seul le régime (mécanisme HMM interne) module le
volume de commandes, ce qui est un mécanisme différent et déjà validé
dans synthetic/engine.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.rng import RngFactory
from enterprise_generator import entities_dim, transactions
from enterprise_generator.marketing import generate_marketing_spend_and_lift

# Réutilisation directe de synthetic/ -- pas de duplication de la
# mécanique régime/saisonnalité.
from synthetic.config import RegimeParams
from synthetic.regimes import simulate_regime_path, regime_ca_multipliers
from synthetic.seasonality import baseline_ca
from synthetic.config import SegmentParams
from synthetic.customers import simulate_cohort


@dataclass
class EnterpriseDataset:
    entreprise: pd.DataFrame
    filiales: pd.DataFrame
    produits: pd.DataFrame
    services: pd.DataFrame
    canaux: pd.DataFrame
    campagnes: pd.DataFrame
    marketing: pd.DataFrame
    clients: pd.DataFrame
    commandes: pd.DataFrame
    lignes_commande: pd.DataFrame
    factures: pd.DataFrame
    paiements: pd.DataFrame
    incidents_livraison: pd.DataFrame
    sav: pd.DataFrame
    retours: pd.DataFrame
    avoirs: pd.DataFrame
    ground_truth: dict = field(default_factory=dict)  # régime, jamais joint aux tables ci-dessus


def _generate_base(profile: EnterpriseProfile, rngf: RngFactory):
    """Partie COMMUNE, indépendante du scénario : dimensions, clients,
    squelette de commandes (dates/client/filiale/canal, sans encore les
    champs dépendants du scénario). Extraite pour être réutilisée par
    generate() (scénario unique) ET generate_with_schedule() (scénario
    qui change en cours d'horizon, cf. plus bas) -- la base d'entités
    (mêmes clients, même catalogue) doit rester identique dans les deux
    cas, seuls les tirages scénarisés (statut commande, mode paiement,
    incident...) doivent différer."""
    dates = pd.date_range("2023-01-01", periods=profile.horizon_simulation_jours, freq="D")
    n_days = len(dates)

    regime_params = RegimeParams()
    regime_path = simulate_regime_path(n_days, regime_params, rngf.get("regimes"))
    regime_mult = regime_ca_multipliers(regime_path, regime_params)
    ca_signal = baseline_ca(
        n_days, profile.ca_mensuel_base, rngf.get("seasonality"),
        pente_tendance=0.0003, amplitude_saisonnalite=0.18,
    ) * regime_mult

    entreprise = entities_dim.generate_entreprise(profile, rngf.get("entreprise"))
    entreprise_id = entreprise.iloc[0]["entreprise_id"]
    filiales = entities_dim.generate_filiales(profile, entreprise_id, rngf.get("filiales"))
    produits = entities_dim.generate_produits(profile, rngf.get("produits"))
    services = entities_dim.generate_services(profile, rngf.get("services"))
    canaux = entities_dim.generate_canaux(profile)
    campagnes = entities_dim.generate_campagnes(canaux, dates, rngf.get("campagnes"))

    marketing, lift_marketing = generate_marketing_spend_and_lift(profile, canaux, dates, rngf.get("marketing"))
    ca_signal = ca_signal * lift_marketing

    segment_params = SegmentParams(
        taux_acquisition_jour=profile.segment_taux_acquisition_jour,
        taux_churn_mensuel=profile.segment_taux_churn_mensuel,
        valeur_moyenne_commande=profile.segment_valeur_moyenne_commande,
    )
    cohort = simulate_cohort(n_days, segment_params, rngf.get("customers"))
    dim_client = entities_dim.instantiate_clients_from_cohort(cohort, "particulier", dates, canaux, rngf.get("clients_geo"))
    clients = entities_dim.assign_client_geo(dim_client, filiales, rngf.get("clients_geo"))

    nb_commandes_jour_moyen = max(1, int(len(clients) / n_days * 4))
    intensite = ca_signal / ca_signal.mean()
    n_commandes_par_jour = np.clip(rngf.get("commandes").poisson(nb_commandes_jour_moyen * intensite), 0, None)

    order_dates, order_clients, order_filiales, order_canaux = [], [], [], []
    clients_sorted = clients.sort_values("date_acquisition").reset_index(drop=True)
    acq_dates = clients_sorted["date_acquisition"].to_numpy()
    client_ids_arr = clients_sorted["client_id"].to_numpy()
    filiale_ids_arr = clients_sorted["filiale_id"].to_numpy()
    canal_ids_arr = canaux["canal_id"].to_numpy()
    cmd_rng = rngf.get("commandes")

    ptr = 0
    for t, n in enumerate(n_commandes_par_jour):
        while ptr < len(acq_dates) and acq_dates[ptr] <= dates[t]:
            ptr += 1
        if n == 0 or ptr == 0:
            continue
        picked_idx = cmd_rng.integers(0, ptr, size=min(n, ptr * 5))
        order_dates.extend([dates[t]] * len(picked_idx))
        order_clients.extend(client_ids_arr[picked_idx].tolist())
        order_filiales.extend(filiale_ids_arr[picked_idx].tolist())
        order_canaux.extend(cmd_rng.choice(canal_ids_arr, size=len(picked_idx)).tolist())

    order_skeleton = pd.DataFrame({
        "date": order_dates, "client_id": order_clients,
        "filiale_id": order_filiales, "canal_id": order_canaux,
    })

    return dict(
        dates=dates, regime_path=regime_path, entreprise=entreprise, filiales=filiales,
        produits=produits, services=services, canaux=canaux, campagnes=campagnes, marketing=marketing,
        clients=clients, order_skeleton=order_skeleton,
    )


def _generate_transactional_chain(base: dict, profile: EnterpriseProfile, scenario, rngf: RngFactory,
                                   order_subset: pd.DataFrame | None = None):
    """Génère Commande -> Ligne_Commande -> Facture -> Paiement ->
    (Incident/SAV/Retour/Avoir) pour UN scénario donné, sur le
    sous-ensemble de commandes fourni (ou tout le squelette si None).
    Isolée pour être appelée plusieurs fois avec des scénarios
    différents sur des plages de dates différentes (generate_with_schedule)."""
    skel = order_subset if order_subset is not None else base["order_skeleton"]
    commandes = transactions.generate_commandes(
        pd.DatetimeIndex(skel["date"]), skel["client_id"].to_numpy(), skel["filiale_id"].to_numpy(),
        skel["canal_id"].to_numpy(), scenario, profile.segment_valeur_moyenne_commande, rngf.get("commandes"),
    )
    lignes_commande = transactions.generate_lignes_commande(
        commandes, base["produits"], base["services"], scenario, rngf.get("lignes_commande"),
        part_lignes_produit=profile.part_lignes_produit,
    )
    factures = transactions.generate_factures(commandes, scenario, rngf.get("factures"))
    paiements = transactions.generate_paiements(factures, scenario, rngf.get("paiements"))
    if profile.incident_livraison_applicable:
        incidents = transactions.generate_incidents_livraison(commandes, scenario, rngf.get("incidents_livraison"))
    else:
        incidents = pd.DataFrame(columns=[
            "incident_id", "commande_id", "date_incident", "type_incident", "delai_impact_jours", "resolu",
        ])
    sav = transactions.generate_sav(commandes, scenario, rngf.get("sav"))
    retours, avoirs = transactions.generate_retours_et_avoirs(lignes_commande, factures, scenario, rngf.get("retours"))
    return dict(commandes=commandes, lignes_commande=lignes_commande, factures=factures, paiements=paiements,
                incidents_livraison=incidents, sav=sav, retours=retours, avoirs=avoirs)


def generate(profile: EnterpriseProfile) -> EnterpriseDataset:
    rngf = RngFactory(profile.seed)
    base = _generate_base(profile, rngf)
    chain = _generate_transactional_chain(base, profile, profile.scenario_params, rngf)
    return EnterpriseDataset(
        entreprise=base["entreprise"], filiales=base["filiales"], produits=base["produits"],
        services=base["services"], canaux=base["canaux"], campagnes=base["campagnes"],
        marketing=base["marketing"], clients=base["clients"],
        ground_truth={"regime_path": base["regime_path"], "dates": base["dates"]},
        **chain,
    )


def generate_with_schedule(profile: EnterpriseProfile, schedule: list[tuple[pd.Timestamp, str]]) -> EnterpriseDataset:
    """Comme generate(), mais le scénario CHANGE en cours d'horizon --
    même base d'entités (mêmes clients, même catalogue, même trajectoire
    de régime/CA), seuls les tirages scénarisés (statut commande, mode
    paiement, incident...) changent à partir de chaque date de bascule.

    `schedule` : liste de (date_debut, nom_scenario) triée par date
    croissante, ex. [(dates[0], "realiste"), (dates[400], "pessimiste")]
    -- le premier segment doit démarrer à la première date de l'horizon.

    Sert à répondre à une question précise : "si l'économie bascule en
    scénario pessimiste à partir du jour 400, la prévision (Phase 5) le
    reflète-t-elle, et avec quel délai selon les features ?" -- cf.
    scripts_demo/demo_bascule_scenario.py pour la démonstration complète.
    """
    from enterprise_generator.config import SCENARIOS

    rngf = RngFactory(profile.seed)
    base = _generate_base(profile, rngf)
    skel = base["order_skeleton"]

    schedule = sorted(schedule, key=lambda x: x[0])
    segments = []
    for i, (start, scenario_name) in enumerate(schedule):
        end = schedule[i + 1][0] if i + 1 < len(schedule) else base["dates"].max() + pd.Timedelta(days=1)
        segments.append((start, end, scenario_name))

    chains = []
    for start, end, scenario_name in segments:
        subset = skel[(skel["date"] >= start) & (skel["date"] < end)]
        if subset.empty:
            continue
        chain = _generate_transactional_chain(base, profile, SCENARIOS[scenario_name], rngf, order_subset=subset)
        chains.append(chain)

    merged = {
        key: pd.concat([c[key] for c in chains], ignore_index=True)
        for key in ["commandes", "lignes_commande", "factures", "paiements", "incidents_livraison", "sav", "retours", "avoirs"]
    }

    return EnterpriseDataset(
        entreprise=base["entreprise"], filiales=base["filiales"], produits=base["produits"],
        services=base["services"], canaux=base["canaux"], campagnes=base["campagnes"],
        marketing=base["marketing"], clients=base["clients"],
        ground_truth={
            "regime_path": base["regime_path"], "dates": base["dates"],
            "scenario_schedule": schedule,  # vérité terrain de la bascule -- jamais dans les tables ci-dessus
        },
        **merged,
    )

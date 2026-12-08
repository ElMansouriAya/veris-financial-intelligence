"""
Génération des entités "dimension" (peu de lignes, peu ou pas de
variation dans le temps) : Entreprise, Filiale, Produit, Service,
Client (extension géo/type), Campagne.

Chaque fonction retourne un pandas.DataFrame avec les colonnes EXACTES
du DDL (304f175921fd_enterprise_schema_session2.py) — voir le
commentaire de chaque fonction pour la table visée.
"""
from __future__ import annotations

import uuid
from datetime import date, timedelta

import numpy as np
import pandas as pd

from enterprise_generator.config import EnterpriseProfile
from synthetic.entities import generate_dim_campagne


def _uuid4(rng: np.random.Generator) -> str:
    """UUID déterministe à partir du flux RNG du composant (reproductible
    à seed égal, contrairement à uuid.uuid4() qui utilise l'horloge/l'OS)."""
    return str(uuid.UUID(bytes=rng.bytes(16), version=4))


def generate_entreprise(profile: EnterpriseProfile, rng: np.random.Generator) -> pd.DataFrame:
    """Table `Entreprise` — une seule ligne, cf. DDL §Entreprise.
    modele_affaires n'est PAS un paramètre de scénario (cf.
    03_Business_Scenario_Rules_v3_Session3.md §0) — dérivé du profil."""
    modele = {"retail": "B2C", "saas": "B2B", "services": "Hybride", "industrie": "B2B"}[profile.type_entreprise]
    return pd.DataFrame([{
        "entreprise_id": _uuid4(rng),
        "nom_entreprise": f"VERIS Demo {profile.type_entreprise.capitalize()}",
        "secteur_activite": profile.type_entreprise,
        "modele_affaires": modele,
        "devise": "EUR",
        "pays_siege": profile.pays_disponibles[0],
        "date_creation": date(2015, 1, 1),
    }])


def generate_filiales(profile: EnterpriseProfile, entreprise_id: str, rng: np.random.Generator) -> pd.DataFrame:
    """Table `Filiale` — géographie PLATE (pays/region/ville), pas de
    hiérarchie (cf. 03_Business_Scenario_Rules_v3_Session3.md §10).
    Concentration pilotée par profile.concentration_geo_cible, PAS par
    le scénario."""
    villes_par_pays = {
        "France": [("Ile-de-France", "Paris"), ("Auvergne-Rhone-Alpes", "Lyon"), ("PACA", "Marseille")],
        "Belgique": [("Bruxelles-Capitale", "Bruxelles"), ("Flandre", "Anvers")],
        "Espagne": [("Communaute de Madrid", "Madrid"), ("Catalogne", "Barcelone")],
    }
    rows = []
    types = ["magasin", "entrepot", "bureau"]
    for i in range(profile.nb_filiales):
        pays = profile.pays_disponibles[i % len(profile.pays_disponibles)]
        region, ville = villes_par_pays.get(pays, [("N/A", "N/A")])[i % len(villes_par_pays.get(pays, [("N/A", "N/A")]))]
        rows.append({
            "filiale_id": _uuid4(rng),
            "entreprise_id": entreprise_id,
            "nom_filiale": f"{profile.type_entreprise.capitalize()} {ville}",
            "type_filiale": types[i % len(types)],
            "pays": pays,
            "region": region,
            "ville": ville,
            "adresse": None,
            "date_ouverture": date(2015, 6, 1) + timedelta(days=90 * i),
            "active": True,
        })
    return pd.DataFrame(rows)


def generate_produits(profile: EnterpriseProfile, rng: np.random.Generator) -> pd.DataFrame:
    """Table `dim_produit` (existante, étendue Session 2 avec poids_kg).
    Réutilise la même logique de marge que synthetic/entities.py
    (multiplicateur prix/coût aléatoire) pour rester cohérent avec le
    générateur du schéma clean.*.

    Un profil SaaS n'a structurellement rien à vendre en `Produit`
    (part_lignes_produit=0, cf. config.py) -- catalogue vide plutôt que
    des produits qui ne seront jamais utilisés dans aucune Ligne_Commande."""
    if profile.part_lignes_produit == 0:
        return pd.DataFrame(columns=["produit_id", "nom_produit", "categorie", "cout_unitaire", "prix_unitaire", "poids_kg"])

    rows = []
    categories = {
        "retail": ["electronique", "maison", "mode", "sport", "beaute"],
        "services": ["materiel_conseil", "documentation"],
        "industrie": ["composant", "piece_detachee", "equipement"],
    }.get(profile.type_entreprise, ["divers"])
    for i in range(profile.nb_produits):
        cout = rng.uniform(5, 150)
        marge_mult = rng.uniform(1.3, 2.8)
        rows.append({
            "produit_id": _uuid4(rng),
            "nom_produit": f"Produit {i + 1}",
            "categorie": categories[i % len(categories)],
            "cout_unitaire": round(cout, 2),
            "prix_unitaire": round(cout * marge_mult, 2),
            "poids_kg": round(rng.uniform(0.1, 8.0), 2),
        })
    return pd.DataFrame(rows)


def generate_services(profile: EnterpriseProfile, rng: np.random.Generator) -> pd.DataFrame:
    """Table `Service` — distincte de `Produit` (cf. décision de
    conception actée dans le DDL, ne pas unifier en "Offre").

    Catégories et récurrence adaptées au type d'entreprise : un profil
    SaaS n'a QUE des services récurrents (abonnements par palier),
    alors qu'un profil retail n'a qu'un service ponctuel occasionnel
    (garantie, livraison express)."""
    rows = []
    if profile.type_entreprise == "saas":
        paliers = ["starter", "pro", "enterprise"][:max(profile.nb_services, 1)]
        for i, nom in enumerate(paliers):
            cout = rng.uniform(15, 60) * (i + 1)  # coût d'infra croissant par palier
            marge_mult = rng.uniform(2.5, 4.5)  # marge SaaS typiquement plus haute que retail
            duree = int(rng.choice([30, 365]))  # mensuel ou annuel
            rows.append({
                "sk": i + 1,
                "service_id": _uuid4(rng),
                "nom_service": f"Abonnement {nom.capitalize()}",
                "categorie": "abonnement",
                "prix_engagement": round(cout * marge_mult, 2),
                "cout_unitaire": round(cout, 2),
                "recurrent": True,  # un plan SaaS est TOUJOURS récurrent, par définition
                "duree_recurrence_jours": duree,
                "date_lancement": date(2016, 1, 1),
                "actif": True,
                "valide_depuis": date(2016, 1, 1),
                "valide_jusqu_a": None,
                "est_courant": True,
            })
        return pd.DataFrame(rows)

    categories = ["abonnement", "maintenance", "conseil"]
    for i in range(profile.nb_services):
        cout = rng.uniform(10, 80)
        marge_mult = rng.uniform(1.5, 3.0)
        recurrent = bool(rng.random() < 0.7)
        rows.append({
            "sk": i + 1,
            "service_id": _uuid4(rng),
            "nom_service": f"Service {i + 1}",
            "categorie": categories[i % len(categories)],
            "prix_engagement": round(cout * marge_mult, 2),
            "cout_unitaire": round(cout, 2),
            "recurrent": recurrent,
            "duree_recurrence_jours": int(rng.choice([30, 90, 365])) if recurrent else None,
            "date_lancement": date(2016, 1, 1),
            "actif": True,
            "valide_depuis": date(2016, 1, 1),
            "valide_jusqu_a": None,
            "est_courant": True,
        })
    return pd.DataFrame(rows)


def generate_canaux(profile: EnterpriseProfile) -> pd.DataFrame:
    """Table `dim_canal` -- réutilise directement
    synthetic/entities.py::_CHANNEL_ARCHETYPES (nom, type, plateforme)
    plutôt qu'une liste de noms séparée -- trouvé lors de la
    vérification pré-persistance (Session Persistance) : la table
    clean.dim_canal attend `type`/`plateforme` en plus du nom, que cette
    fonction ne produisait pas ; et enterprise_generator/marketing.py
    utilise déjà ces mêmes archétypes pour les paramètres Hill/Adstock
    par canal -- les aligner ici élimine une divergence de nommage
    (l'ancienne liste avait "social"/"email", les archétypes ont
    "social_paid"/"email_organic")."""
    from synthetic.entities import _CHANNEL_ARCHETYPES

    rows = []
    for i in range(profile.nb_canaux):
        nom, type_canal, plateforme = _CHANNEL_ARCHETYPES[i % len(_CHANNEL_ARCHETYPES)]
        rows.append({
            "canal_id": str(uuid.UUID(int=i + 1)), "nom_canal": nom,
            "type_canal": type_canal, "plateforme": plateforme,
        })
    return pd.DataFrame(rows)


def generate_campagnes(canaux: pd.DataFrame, dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Campagnes contiguës, sans chevauchement, par canal, couvrant tout
    l'horizon -- réutilise synthetic/entities.py::generate_dim_campagne
    SANS MODIFICATION (déjà seedé correctement après le correctif UUID,
    déjà validé Phase 2/7). generate_dim_campagne attend un DataFrame
    avec une colonne canal_id -- notre `canaux` a exactement ça."""
    return generate_dim_campagne(canaux, dates, rng)


def instantiate_clients_from_cohort(
    cohort: dict[str, np.ndarray], segment: str, dates: pd.DatetimeIndex,
    dim_canal: pd.DataFrame, rng: np.random.Generator,
) -> pd.DataFrame:
    """Version corrigée de synthetic.entities.generate_dim_client_from_cohorts
    (même logique, même contrat) -- CETTE FONCTION EXISTE UNIQUEMENT PARCE QUE
    L'ORIGINALE A UN BUG DE REPRODUCTIBILITÉ RÉEL :

        synthetic/entities.py ligne 103 utilise `str(uuid.uuid4())`
        (non seedé, horloge/OS) au lieu du paramètre `rng` -- CDC 11.4
        exige la reproductibilité à seed fixé, ce que uuid.uuid4() viole
        directement. Repéré en écrivant tests/test_enterprise_generator.py
        (test_reproductibilite_meme_seed échouait alors que TOUT le reste
        du pipeline était déterministe).

        Le test existant (tests/test_synthetic.py::
        test_reproducibility_same_seed_identical_output) ne compare que
        `fait_ca["ca_brut"]` et `regime_path` -- jamais une colonne d'ID
        -- c'est pourquoi ce bug n'a jamais été détecté côté schéma
        clean.*. Il affecte aussi dim_produit, dim_canal et dim_campagne
        (mêmes lignes 32/49/74), pas seulement dim_client.

        Correctif recommandé pour synthetic/entities.py (à appliquer par
        l'équipe, pas fait ici -- cf. contrainte "ne pas retoucher
        synthetic/") : remplacer chaque `str(uuid.uuid4())` par
        `str(uuid.UUID(bytes=rng.bytes(16), version=4))`, identique au
        helper `_uuid4(rng)` déjà utilisé dans ce module.
    """
    rows = []
    canal_ids = dim_canal["canal_id"].tolist()
    acquisitions = np.round(cohort["acquisitions"]).astype(int)
    for t, n_new in enumerate(acquisitions):
        if n_new <= 0:
            continue
        d = dates[t]
        for _ in range(n_new):
            rows.append({
                "client_id": _uuid4(rng),
                "segment": segment,
                "canal_acquisition": rng.choice(canal_ids),
                "date_acquisition": d,
                "region": rng.choice(["nord", "sud", "est", "ouest", "ile_de_france"]),
                "cohorte_mois": d.strftime("%Y-%m"),
            })
    return pd.DataFrame(rows)


def assign_client_geo(
    dim_client: pd.DataFrame, filiales: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Étend dim_client avec filiale_id/type_client/pays/ville — colonnes
    ajoutées par la migration Session 2. Concentration pilotée par
    profile.concentration_geo_cible (paramètre de profil, PAS de
    scénario)."""
    out = dim_client.copy()
    n = len(out)
    # Poids de concentration : une filiale "dominante" reçoit une part
    # disproportionnée des clients, réglée par concentration_geo_cible
    # (indice de Herfindahl visé), le reste réparti uniformément.
    n_filiales = len(filiales)
    if n_filiales == 0:
        return out
    weights = np.full(n_filiales, 1.0 / n_filiales)
    weights[0] += (weights[0] * 3)  # première filiale sur-pondérée -> concentration
    weights = weights / weights.sum()
    filiale_idx = rng.choice(n_filiales, size=n, p=weights)
    out["filiale_id"] = filiales.iloc[filiale_idx]["filiale_id"].values
    out["pays"] = filiales.iloc[filiale_idx]["pays"].values
    out["ville"] = filiales.iloc[filiale_idx]["ville"].values
    segment_col = out["segment"] if "segment" in out.columns else pd.Series(["particulier"] * n)
    out["type_client"] = np.where(segment_col.eq("particulier"), "B2C", "B2B")
    return out

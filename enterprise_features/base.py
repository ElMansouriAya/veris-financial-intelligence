"""
Socle du module de features (Phase 4, schéma Entreprise).

Portée assumée (à ne pas dépasser silencieusement) : seules les
catégories A, B, C, D, E, G de 03_Feature_Specification.md sont
calculables à partir de ce que enterprise_generator/ produit
aujourd'hui. F (Marketing) a les données sources désormais générées
(campagnes + dépense par canal, voir enterprise_generator/marketing.py)
mais ses features ne sont pas encore câblées dans ce module ; H
(Signaux Externes) vient de clean.ext_macro/ext_sentiment (Phase 3,
hors périmètre de ce module) ; I (Risque) et J (Santé de l'Entreprise)
sont calculés en aval par les Phases 6/8, pas par le Feature Store
lui-même.

Discipline anti-fuite (cohérent avec features/leakage_audit.py côté
schéma clean.*) : toute fonction "au jour J" ne doit utiliser QUE des
données dont la date <= J. Les fonctions de fenêtre glissante exigent
une fenêtre pleine (pas de valeur partielle silencieuse en début
d'historique) -- retournent NaN plutôt qu'une moyenne biaisée sur un
échantillon incomplet.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from enterprise_generator.engine import EnterpriseDataset

_DATE_COLUMNS = {
    "commandes": ["date_commande"],
    "lignes_commande": [],
    "factures": ["date_facture"],
    "paiements": ["date_echeance", "date_paiement_reel"],
    "incidents_livraison": ["date_incident"],
    "sav": ["date_ouverture", "date_resolution"],
    "retours": ["date_retour"],
    "avoirs": ["date_avoir"],
    "clients": ["date_acquisition"],
}


@dataclass
class FeatureInputs:
    """Vue normalisée des tables nécessaires au calcul de features --
    dates casées en datetime64, quel que soit le point d'entrée
    (CSV ou EnterpriseDataset en mémoire)."""

    commandes: pd.DataFrame
    lignes_commande: pd.DataFrame
    factures: pd.DataFrame
    paiements: pd.DataFrame
    incidents_livraison: pd.DataFrame
    sav: pd.DataFrame
    retours: pd.DataFrame
    avoirs: pd.DataFrame
    clients: pd.DataFrame
    produits: pd.DataFrame
    services: pd.DataFrame
    filiales: pd.DataFrame

    @classmethod
    def from_dataset(cls, ds: EnterpriseDataset) -> "FeatureInputs":
        tables = {
            name: getattr(ds, name).copy()
            for name in ["commandes", "lignes_commande", "factures", "paiements",
                         "incidents_livraison", "sav", "retours", "avoirs",
                         "clients", "produits", "services", "filiales"]
        }
        return cls(**_cast_dates(tables))

    @classmethod
    def from_csv_dir(cls, path: str | Path) -> "FeatureInputs":
        path = Path(path)
        tables = {}
        for name in ["commandes", "lignes_commande", "factures", "paiements",
                      "incidents_livraison", "sav", "retours", "avoirs",
                      "clients", "produits", "services", "filiales"]:
            tables[name] = pd.read_csv(path / f"{name}.csv")
        return cls(**_cast_dates(tables))

    @classmethod
    def from_postgres(cls, engine, entreprise_id: str | None = None) -> "FeatureInputs":
        """Lit depuis clean.* (schéma Entreprise, persisté via
        enterprise_generator/persist.py) -- même contrat de sortie que
        from_dataset/from_csv_dir, source différente. Les noms de champ
        FeatureInputs (pluriel, français) diffèrent des noms de table
        SQL (singulier) -- correspondance explicite ci-dessous plutôt
        que supposée. entreprise_id filtre sur une seule entreprise si
        fourni (plusieurs peuvent coexister en base) ; sinon lit tout."""
        table_by_field = {
            "commandes": "commande", "lignes_commande": "ligne_commande", "factures": "facture",
            "paiements": "paiement", "incidents_livraison": "incident_livraison", "sav": "sav",
            "retours": "retour", "avoirs": "avoir", "clients": "dim_client",
            "produits": "dim_produit", "services": "service", "filiales": "filiale",
        }
        # Colonnes portant filiale_id -- seul filon pour restreindre par
        # entreprise sans jointure explicite sur chaque table (commande
        # n'a pas d'entreprise_id direct, seulement via filiale_id).
        tables_with_filiale_id = {"clients", "filiales"}

        tables = {}
        filiale_ids = None
        if entreprise_id is not None:
            filiale_ids = pd.read_sql(
                "SELECT filiale_id FROM clean.filiale WHERE entreprise_id = %(eid)s",
                engine, params={"eid": entreprise_id},
            )["filiale_id"].tolist()

        for field, table in table_by_field.items():
            query = f"SELECT * FROM clean.{table}"
            if entreprise_id is not None and field in tables_with_filiale_id and filiale_ids:
                placeholders = ",".join(f"'{fid}'" for fid in filiale_ids)
                query += f" WHERE filiale_id IN ({placeholders})"
            tables[field] = pd.read_sql(query, engine)

        # commandes/factures/paiements/... se rattachent a l'entreprise
        # via client_id -> clients deja filtres -- pas via une colonne
        # entreprise_id/filiale_id directe sur ces tables elles-memes.
        if entreprise_id is not None and filiale_ids:
            client_ids = set(tables["clients"]["client_id"])
            tables["commandes"] = tables["commandes"][tables["commandes"]["client_id"].isin(client_ids)]
            commande_ids = set(tables["commandes"]["commande_id"])
            tables["lignes_commande"] = tables["lignes_commande"][tables["lignes_commande"]["commande_id"].isin(commande_ids)]
            tables["factures"] = tables["factures"][tables["factures"]["commande_id"].isin(commande_ids)]
            facture_ids = set(tables["factures"]["facture_id"])
            tables["paiements"] = tables["paiements"][tables["paiements"]["facture_id"].isin(facture_ids)]
            tables["avoirs"] = tables["avoirs"][tables["avoirs"]["facture_id"].isin(facture_ids)]
            tables["incidents_livraison"] = tables["incidents_livraison"][tables["incidents_livraison"]["commande_id"].isin(commande_ids)]
            tables["sav"] = tables["sav"][tables["sav"]["commande_id"].isin(commande_ids)]
            tables["retours"] = tables["retours"][tables["retours"]["commande_id"].isin(commande_ids)]

        return cls(**_cast_dates(tables))


def _cast_dates(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    for name, cols in _DATE_COLUMNS.items():
        for col in cols:
            if col in tables[name].columns:
                tables[name][col] = pd.to_datetime(tables[name][col])
    return tables


def full_date_range(inputs: FeatureInputs) -> pd.DatetimeIndex:
    """Horizon complet couvert par les commandes -- référence commune à
    toutes les séries journalières pour qu'elles soient alignées."""
    start = inputs.commandes["date_commande"].min()
    end = inputs.commandes["date_commande"].max()
    return pd.date_range(start, end, freq="D")


def rolling_full_window(series: pd.Series, window: int, agg: str) -> pd.Series:
    """Moyenne/écart-type/min/max glissants EXIGEANT une fenêtre pleine
    -- NaN tant qu'on n'a pas `window` observations, pas de biais de
    démarrage silencieux."""
    return getattr(series.rolling(window=window, min_periods=window), agg)()


def lag(series: pd.Series, n: int) -> pd.Series:
    return series.shift(n)

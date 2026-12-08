"""
Assemble la table de features journalière (A+B+C) et les résumés
D/E/G (moins granulaires par nature -- catalogue, segments,
géographie) à partir d'un EnterpriseDataset ou d'un export CSV.

F (Marketing), H (Signaux Externes), I (Risque), J (Santé de
l'Entreprise) sont hors périmètre -- cf. docstring de base.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from enterprise_features.base import FeatureInputs, full_date_range
from enterprise_features import revenue, orders, payments, products, clients, geography


@dataclass
class FeatureSet:
    daily: pd.DataFrame                  # A + B + C + E(partielle), une ligne par jour
    catalogue_summary: dict              # D, résumé (pas journalier)
    clients_summary: dict                # E, résumé
    geographie: pd.DataFrame             # G.1/G.2, une ligne par filiale
    divergence_momentum_filiale: pd.DataFrame  # G.3, journalier par filiale
    concentration_geographique: dict     # G.4


def build_all(inputs: FeatureInputs) -> FeatureSet:
    dates = full_date_range(inputs)

    rev = revenue.build_revenue_features(inputs, dates)
    ord_ = orders.build_order_features(inputs, dates)
    pay = payments.build_payment_features(inputs, dates)
    cli_daily, cli_summary = clients.build_client_features(inputs, dates)

    daily = rev.merge(ord_, on="date").merge(pay, on="date").merge(cli_daily, on="date")

    catalogue_summary = products.build_product_features_summary(inputs)

    ca_filiale = geography.ca_par_filiale(inputs)
    geo = geography.part_ca_region(ca_filiale)
    concentration = {
        "par_filiale": geography.concentration_geographique(ca_filiale, "filiale"),
        "par_region": geography.concentration_geographique(ca_filiale, "region"),
    }
    divergence = geography.divergence_momentum_filiale(inputs, dates)

    return FeatureSet(
        daily=daily,
        catalogue_summary=catalogue_summary,
        clients_summary=cli_summary,
        geographie=geo.reset_index(),
        divergence_momentum_filiale=divergence.reset_index().rename(columns={"index": "date"}),
        concentration_geographique=concentration,
    )

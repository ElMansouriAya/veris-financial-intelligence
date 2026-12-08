from __future__ import annotations
"""
Dimension table generation — clean.dim_produit / dim_canal / dim_client /
dim_campagne (CDC 7.2). These are semi-static reference data; the bulk of
the day-by-day stochastic modeling lives in the other synthetic/* modules.
Client rows are the one exception: they're generated FROM the cohort
acquisition flow (customers.py) rather than independently, so headcount
stays consistent with the aggregate model that drives revenue.
"""

import uuid

import numpy as np
import pandas as pd

from synthetic.config import BusinessProfile

_CATEGORIES = ["electronique", "maison", "mode", "sport", "beaute"]
_CHANNEL_ARCHETYPES = [
    ("paid_search", "paid", "google_ads"),
    ("social_paid", "paid", "meta_ads"),
    ("email_organic", "organic", "newsletter"),
    ("referral", "referral", "partenaires"),
]
_REGIONS = ["nord", "sud", "est", "ouest", "ile_de_france"]


def generate_dim_produit(profile: BusinessProfile, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(profile.nb_produits):
        cout_unitaire = float(rng.uniform(8, 120))
        marge = rng.uniform(1.3, 2.8)  # price = cost * margin multiplier
        rows.append({
            "produit_id": str(uuid.UUID(bytes=rng.bytes(16))),
            "nom": f"Produit {i + 1:03d}",
            "categorie": _CATEGORIES[i % len(_CATEGORIES)],
            "sous_categorie": f"{_CATEGORIES[i % len(_CATEGORIES)]}_sub{(i // len(_CATEGORIES)) + 1}",
            "prix_unitaire": round(cout_unitaire * marge, 2),
            "cout_unitaire": round(cout_unitaire, 2),
            "date_lancement": None,  # filled below relative to horizon start
            "actif": True,
        })
    return pd.DataFrame(rows)


def generate_dim_canal(profile: BusinessProfile, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(profile.nb_canaux):
        nom, type_canal, plateforme = _CHANNEL_ARCHETYPES[i % len(_CHANNEL_ARCHETYPES)]
        rows.append({
            "canal_id": str(uuid.UUID(bytes=rng.bytes(16))),
            "nom": nom if i < len(_CHANNEL_ARCHETYPES) else f"{nom}_{i}",
            "type": type_canal,
            "plateforme": plateforme,
        })
    return pd.DataFrame(rows)


def generate_dim_campagne(dim_canal: pd.DataFrame, dates: pd.DatetimeIndex,
                           rng: np.random.Generator) -> pd.DataFrame:
    """Back-to-back, non-overlapping campaigns per channel spanning the ENTIRE
    horizon (no gaps) — every (date, canal) pair must resolve to exactly one
    campagne_id for fait_marketing's FK, otherwise daily spend has nowhere
    to attribute to. Campaign boundaries double as candidate structural
    breaks for the MMM (Phase 7)."""
    rows = []
    horizon_days = len(dates)
    for _, canal in dim_canal.iterrows():
        cursor = 0
        while cursor < horizon_days:
            duration = int(rng.integers(21, 60))
            end_offset = min(cursor + duration, horizon_days) - 1
            start = dates[cursor]
            end = dates[end_offset]
            rows.append({
                "campagne_id": str(uuid.UUID(bytes=rng.bytes(16))),
                "canal_id": canal["canal_id"],
                "date_debut": start,
                "date_fin": end,
                "budget": float(rng.uniform(5_000, 50_000)),
                "objectif": rng.choice(["acquisition", "notoriete", "conversion"]),
                "statut": "terminee" if end < dates[-1] else "active",
            })
            cursor = end_offset + 1
    return pd.DataFrame(rows)


def generate_dim_client_from_cohorts(cohorts: dict[str, dict[str, np.ndarray]],
                                      dates: pd.DatetimeIndex, dim_canal: pd.DataFrame,
                                      rng: np.random.Generator) -> pd.DataFrame:
    """Instantiates individual client rows from each segment's daily
    acquisitions array, so total client headcount matches the aggregate
    cohort model in customers.py exactly (no independent re-simulation)."""
    rows = []
    canal_ids = dim_canal["canal_id"].tolist()

    for segment, cohort in cohorts.items():
        acquisitions = np.round(cohort["acquisitions"]).astype(int)
        for t, n_new in enumerate(acquisitions):
            if n_new <= 0:
                continue
            date = dates[t]
            for _ in range(n_new):
                rows.append({
                    "client_id": str(uuid.UUID(bytes=rng.bytes(16))),
                    "segment": segment,
                    "canal_acquisition": rng.choice(canal_ids),
                    "date_acquisition": date,
                    "region": rng.choice(_REGIONS),
                    "cohorte_mois": date.strftime("%Y-%m"),
                })

    return pd.DataFrame(rows)


def generate_fait_evt_client(cohorts: dict[str, dict[str, np.ndarray]],
                              dim_client: pd.DataFrame, dates: pd.DatetimeIndex,
                              rng: np.random.Generator) -> pd.DataFrame:
    """Signup events come directly from dim_client.date_acquisition (one per
    client, no sampling ambiguity). Churn events are sampled day-by-day from
    each segment's not-yet-churned, already-acquired client pool, tracking a
    per-segment 'already churned' set so no client churns twice -- this is
    the one place we bridge the aggregate cohort counts (customers.py) back
    to specific client_id rows."""
    events = []

    # Signups: exact, one row per client
    for _, client in dim_client.iterrows():
        events.append({
            "client_id": client["client_id"], "date": client["date_acquisition"],
            "type_evt": "signup", "produit_id": None,
        })

    # Churn: approximate from aggregate counts, tracked per segment to avoid double-churn
    for segment, cohort in cohorts.items():
        seg_clients = dim_client[dim_client["segment"] == segment].sort_values("date_acquisition")
        acquired_dates = seg_clients["date_acquisition"].values
        client_ids = seg_clients["client_id"].values
        already_churned: set[str] = set()

        churned_counts = np.round(cohort["churned"]).astype(int)
        for t, n_churn in enumerate(churned_counts):
            if n_churn <= 0:
                continue
            date = dates[t]
            eligible_mask = (acquired_dates <= np.datetime64(date))
            eligible_ids = [cid for cid in client_ids[eligible_mask] if cid not in already_churned]
            if not eligible_ids:
                continue
            n_pick = min(n_churn, len(eligible_ids))
            picked = rng.choice(eligible_ids, size=n_pick, replace=False)
            for cid in picked:
                already_churned.add(cid)
                events.append({"client_id": cid, "date": date, "type_evt": "churn", "produit_id": None})

    return pd.DataFrame(events)

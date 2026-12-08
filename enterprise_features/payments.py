"""Section C — Paiements."""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_features.base import FeatureInputs


def encours_a_recevoir_30j(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """C.1 — somme des montant_echeance planifiés dont l'échéance tombe
    dans les 30 jours SUIVANT chaque date J (information déjà connue à
    l'avance, pas une projection statistique)."""
    planifies = inputs.paiements[inputs.paiements["statut"] == "planifie"][["date_echeance", "montant_echeance"]]
    out = pd.Series(index=dates, dtype=float)
    for d in dates:
        fenetre = planifies[(planifies["date_echeance"] > d) & (planifies["date_echeance"] <= d + pd.Timedelta(days=30))]
        out.loc[d] = fenetre["montant_echeance"].sum()
    return out


def taux_defaut_paiement_90j(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """C.2 — part des paiements échus (échéance <= J) en défaut, sur les
    90 derniers jours d'échéance."""
    p = inputs.paiements
    echus = p[p["statut"].isin(["paye", "en_retard", "defaut"])]
    total_90j = echus.set_index("date_echeance").resample("D").size().reindex(dates, fill_value=0).rolling(90, min_periods=90).sum()
    defaut_90j = echus[echus["statut"] == "defaut"].set_index("date_echeance").resample("D").size().reindex(dates, fill_value=0).rolling(90, min_periods=90).sum()
    return defaut_90j / total_90j.replace(0, np.nan)


def taux_retard_paiement_30j(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """C.3 — part des paiements honorés en retard, sur 30 jours."""
    p = inputs.paiements
    honores = p[p["statut"].isin(["paye", "en_retard"])].copy()
    total_30j = honores.set_index("date_echeance").resample("D").size().reindex(dates, fill_value=0).rolling(30, min_periods=30).sum()
    retard_30j = honores[honores["statut"] == "en_retard"].set_index("date_echeance").resample("D").size().reindex(dates, fill_value=0).rolling(30, min_periods=30).sum()
    return retard_30j / total_30j.replace(0, np.nan)


def delai_moyen_paiement_facture(inputs: FeatureInputs, dates: pd.DatetimeIndex, fenetre_jours: int = 30) -> pd.Series:
    """C.4 — délai moyen (date_paiement_reel - date_facture)."""
    p = inputs.paiements[inputs.paiements["date_paiement_reel"].notna()].merge(
        inputs.factures[["facture_id", "date_facture"]], on="facture_id"
    )
    p["delai"] = (p["date_paiement_reel"] - p["date_facture"]).dt.days
    daily_mean = p.groupby("date_paiement_reel")["delai"].mean().reindex(dates)
    return daily_mean.rolling(fenetre_jours, min_periods=fenetre_jours).mean()


def repartition_modes_paiement(inputs: FeatureInputs, dates: pd.DatetimeIndex, fenetre_jours: int = 30) -> pd.DataFrame:
    """C.5 — part de chaque mode_paiement, fenêtre glissante de 30j.

    Compte au niveau FACTURE (un mode_paiement par facture), pas au
    niveau ligne de Paiement -- une facture en 5 tranches produit 5
    lignes dans la table Paiement pour un seul mode réel ; les compter
    telles quelles surpondèrerait mécaniquement 'tranches' (bug trouvé
    et corrigé pendant le développement : sortait à 82% au lieu de la
    cible calibrée 49,6%)."""
    par_facture = inputs.paiements.groupby("facture_id").agg(
        mode_paiement=("mode_paiement", "first"),
        date_reference=("date_echeance", "min"),
    ).set_index("date_reference")
    out = {}
    for mode in ["direct", "tranches", "differe"]:
        counts = par_facture[par_facture["mode_paiement"] == mode].resample("D").size().reindex(dates, fill_value=0)
        out[mode] = counts.rolling(fenetre_jours, min_periods=fenetre_jours).sum()
    df = pd.DataFrame(out)
    total = df.sum(axis=1).replace(0, np.nan)
    return df.div(total, axis=0).add_prefix("part_paiement_")


def taux_reussite_tranches(inputs: FeatureInputs, dates: pd.DatetimeIndex, fenetre_jours: int = 30) -> pd.Series:
    """C.6 — parmi les factures en tranches ARRIVÉES À TERME (dernière
    échéance <= J), la part entièrement honorée sans défaut."""
    p = inputs.paiements[inputs.paiements["mode_paiement"] == "tranches"]
    if p.empty:
        return pd.Series(np.nan, index=dates)
    par_facture = p.groupby("facture_id").agg(
        derniere_echeance=("date_echeance", "max"),
        tout_paye=("statut", lambda s: (s == "paye").all()),
        a_defaut=("statut", lambda s: (s == "defaut").any()),
    )
    par_facture["reussite"] = par_facture["tout_paye"] & ~par_facture["a_defaut"]
    daily = par_facture.groupby("derniere_echeance")["reussite"]
    total = daily.count().reindex(dates, fill_value=0).rolling(fenetre_jours, min_periods=fenetre_jours).sum()
    reussies = daily.sum().reindex(dates, fill_value=0).rolling(fenetre_jours, min_periods=fenetre_jours).sum()
    return reussies / total.replace(0, np.nan)


def build_payment_features(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame({
        "date": dates,
        "encours_a_recevoir_30j": encours_a_recevoir_30j(inputs, dates).values,
        "taux_defaut_paiement_90j": taux_defaut_paiement_90j(inputs, dates).values,
        "taux_retard_paiement_30j": taux_retard_paiement_30j(inputs, dates).values,
        "delai_moyen_paiement_facture": delai_moyen_paiement_facture(inputs, dates).values,
        "taux_reussite_tranches": taux_reussite_tranches(inputs, dates).values,
    }).set_index("date")
    out = out.join(repartition_modes_paiement(inputs, dates))
    return out.reset_index()

"""
Dépense marketing et effet sur l'intensité de commande, par canal.

Réutilise synthetic/marketing.py (Hill + Adstock) SANS MODIFICATION --
même mécanisme déjà validé en Phase 2 (génération) et Phase 7 (MMM y
retrouve exactement cette même paramétrisation Hill/Adstock, ce qui est
précisément pourquoi le MMM a une chance de recouvrer les vrais
paramètres, cf. causal/mmm.py). Pas de logique marketing réinventée ici.

Le lift par canal devient un facteur multiplicatif SUPPLÉMENTAIRE sur
`ca_signal` dans engine.py::_generate_base, au même titre que
régime × saisonnalité -- cohérent avec le principe déjà établi
(§4 du brief) : marketing = générateur de paramètres pour la simulation
d'événements, jamais une formule directe du CA.

Portée : Marketing/Campagne (catégorie F) est HORS PÉRIMÈTRE de
03_Business_Scenario_Rules_v3_Session3.md -- les paramètres de canal
(alpha_decroissance, lambda_saturation, beta_force) et le budget global
restent donc [Estimation métier -- non calibrée], repris tels quels de
synthetic/config.py::BusinessProfile.channel_params, pas recalibrés
séparément ici.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_generator.config import EnterpriseProfile
from synthetic.config import BusinessProfile
from synthetic.marketing import channel_effect


def generate_marketing_spend_and_lift(
    profile: EnterpriseProfile, canaux: pd.DataFrame, dates: pd.DatetimeIndex, rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Retourne (marketing_df, lift_agrege) où :
    - marketing_df : une ligne par (date, canal_id), colonne `depense`
      -- c'est l'entrée directe dont Causal AI (MMM) a besoin plus tard
      (une colonne de dépense par canal, pas un total agrégé).
    - lift_agrege : un array (n_days,) combinant l'effet des canaux
      (moyenne des contributions Hill/Adstock, +1 pour rester un
      multiplicateur centré autour de 1.0 comme régime_mult) -- destiné
      à multiplier ca_signal dans engine.py, jamais utilisé seul comme
      cible.
    """
    n_days = len(dates)
    n_canaux = len(canaux)
    budget_total_mensuel = profile.ca_mensuel_base * profile.budget_marketing_pct_ca
    budget_journalier_moyen_par_canal = (budget_total_mensuel / 30.0) / max(n_canaux, 1)

    # Réutilise directement les archétypes de canal de synthetic/config.py
    # (paid_search/social/email/referral, dans cet ordre) -- pas de
    # nouveaux paramètres inventés pour ce module.
    ref_profile = BusinessProfile(nb_canaux=n_canaux)

    rows = []
    lift_par_canal = np.zeros((n_canaux, n_days))
    for i, (_, canal) in enumerate(canaux.iterrows()):
        params = ref_profile.channel_for(i)
        spend, effect = channel_effect(n_days, budget_journalier_moyen_par_canal, params, rng)
        lift_par_canal[i] = effect
        for t in range(n_days):
            rows.append({"date": dates[t], "canal_id": canal["canal_id"], "depense": float(spend[t])})

    marketing_df = pd.DataFrame(rows)
    lift_agrege = 1.0 + lift_par_canal.mean(axis=0)  # centré sur 1.0, comme regime_mult
    return marketing_df, lift_agrege

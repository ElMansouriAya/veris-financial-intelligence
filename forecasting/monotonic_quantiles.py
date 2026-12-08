from __future__ import annotations
"""
Assemblage de quantiles avec non-croisement garanti PAR CONSTRUCTION
(pas par correction statistique après coup) -- retenu après que deux
approches precedentes se soient revelees insuffisantes ou contre-
productives, mesure empiriquement dans ce meme projet :

1. Rearrangement seul (tri, quantile_rearrangement.py) : corrige le
   resultat SERVI, mais ne reduit pas le taux de desaccord sous-jacent
   entre modeles independants -- une correction statistique, pas
   structurelle.
2. Partager la meme famille de modeles pour tous les niveaux (essaye
   avant celui-ci) : le taux de croisement a EMPIRIQUEMENT AUGMENTE
   (42-61% contre 30-40% avant), pas diminue. Des modeles de quantile
   entraines independamment (meme famille, memes donnees, memes
   hyperparametres) n'ont AUCUNE garantie integree de rester dans le
   bon ordre entre eux -- LightGBM optimise chaque niveau alpha
   separement, sans aucune contrainte croisee entre niveaux.

CETTE approche garantit l'ordre par CONSTRUCTION MATHEMATIQUE, pas par
probabilite : chaque quantile au-dela de P50 est calcule comme le
quantile precedent PLUS un ecart TOUJOURS STRICTEMENT POSITIF (via
softplus, une approximation lisse et numeriquement stable de max(z,0)
qui n'est jamais exactement egale a zero), en cascade vers l'exterieur
depuis P50 (l'ancre, jamais modifie). P75 ne peut structurellement
jamais etre inferieur ou egal a P50, quelle que soit la prediction
brute du modele sous-jacent -- ce n'est plus une propriete
statistiquement probable, c'est une consequence directe de la formule.
"""

import numpy as np

EPSILON = 1e-9  # garantit une inegalite STRICTE meme dans le cas extreme
# ou softplus(z) sous-flotte vers exactement 0.0 (z tres negatif)


def softplus(z: np.ndarray) -> np.ndarray:
    """log(1+exp(z)) -- toujours strictement positif, approxime max(z,0)
    de facon lisse. np.logaddexp(0, z) est la version numeriquement
    stable (pas d'overflow pour z grand, pas de sous-flottement
    incontrole pour z tres negatif)."""
    return np.logaddexp(0, np.asarray(z, dtype=float)) + EPSILON


def assemble_monotonic_quantiles(raw_predictions: dict) -> dict:
    """raw_predictions : {niveau: array} pour les niveaux 0.05, 0.10,
    0.25, 0.50, 0.75, 0.90, 0.95 -- typiquement les predictions BRUTES
    et INDEPENDANTES de final_models (potentiellement deja calibrees
    par une marge conforme additive, voir conformal.py::get_calibration_margins).

    Retourne un nouveau dict, memes cles, valeurs recalculees pour
    garantir p05 <= p10 <= p25 <= p50 <= p75 <= p90 <= p95 PAR
    CONSTRUCTION -- en partant de p50 (inchange, l'ancre) et en
    cascadant vers l'exterieur des deux cotes. Chaque inegalite est
    stricte (voir EPSILON), pas seulement large."""
    p50 = np.asarray(raw_predictions[0.50], dtype=float)

    p75 = p50 + softplus(np.asarray(raw_predictions[0.75], dtype=float) - p50)
    p90 = p75 + softplus(np.asarray(raw_predictions[0.90], dtype=float) - p75)
    p95 = p90 + softplus(np.asarray(raw_predictions[0.95], dtype=float) - p90)

    p25 = p50 - softplus(p50 - np.asarray(raw_predictions[0.25], dtype=float))
    p10 = p25 - softplus(p25 - np.asarray(raw_predictions[0.10], dtype=float))
    p05 = p10 - softplus(p10 - np.asarray(raw_predictions[0.05], dtype=float))

    return {0.05: p05, 0.10: p10, 0.25: p25, 0.50: p50, 0.75: p75, 0.90: p90, 0.95: p95}


def raw_disagreement_rate(raw_predictions: dict, levels: list) -> float:
    """Diagnostic, PAS un critere de blocage : mesure a quelle frequence
    les predictions BRUTES (avant cascade) etaient deja dans le bon
    ordre entre elles -- c'est-a-dire, a quel point le desaccord entre
    modeles independants est frequent en amont. Contrairement a
    l'ancien crossing_rate (voir cross_validation.py), ce chiffre ne
    reflete PLUS un risque pour ce qui est servi (toujours garanti
    correct desormais) -- seulement un signal de qualite/monitoring sur
    la coherence des modeles sous-jacents entre eux."""
    stacked = np.column_stack([np.asarray(raw_predictions[lv], dtype=float) for lv in levels])
    was_monotonic = np.all(np.diff(stacked, axis=1) >= 0, axis=1)
    n = len(was_monotonic)
    return float((~was_monotonic).sum() / n) if n else 0.0

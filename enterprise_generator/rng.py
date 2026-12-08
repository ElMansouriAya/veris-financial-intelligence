"""
Même principe que synthetic/rng.py (CDC 11.4) : un flux nommé et
indépendant par composant, dérivé d'un seul seed via SeedSequence.spawn(),
pour que l'ajout d'un composant ne modifie jamais la sortie d'un autre.

Composants supplémentaires par rapport à synthetic/rng.py, propres au
schéma Entreprise (les 10 premiers gardent le même ordre que
synthetic/rng.py pour que le régime/la saisonnalité produisent EXACTEMENT
le même signal macro à seed égal, avant de générer les entités
transactionnelles).
"""
import numpy as np

_COMPONENT_ORDER = [
    # -- identiques à synthetic/rng.py, même ordre --
    "regimes",
    "seasonality",
    "marketing",
    "customers",
    "shocks",
    "sentiment",
    "costs",
    "entities",
    "noise",
    "orders",
    # -- nouveaux, spécifiques au schéma Entreprise (append-only) --
    "entreprise",
    "filiales",
    "produits",
    "services",
    "campagnes",
    "commandes",
    "lignes_commande",
    "factures",
    "paiements",
    "incidents_livraison",
    "sav",
    "retours",
    "avoirs",
    "clients_geo",
]


class RngFactory:
    """Identique en comportement à synthetic.rng.RngFactory — dupliqué
    plutôt qu'importé pour ne pas coupler ce module à synthetic/ au-delà
    de ce qui est nécessaire (seuls regimes.py et seasonality.py sont
    réellement réutilisés, cf. engine.py)."""

    def __init__(self, seed: int):
        self._seed = seed
        root = np.random.SeedSequence(seed)
        children = root.spawn(len(_COMPONENT_ORDER))
        self._streams = {
            name: np.random.default_rng(child)
            for name, child in zip(_COMPONENT_ORDER, children)
        }

    def get(self, component: str) -> np.random.Generator:
        if component not in self._streams:
            raise KeyError(
                f"Unknown RNG component '{component}'. "
                f"Add it to _COMPONENT_ORDER in rng.py (append-only)."
            )
        return self._streams[component]

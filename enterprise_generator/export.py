"""Export des tables du dataset Entreprise en CSV. La vérité terrain
(régime) est exportée à part, jamais mélangée aux tables sources --
même principe que synthetic/export.py."""
from __future__ import annotations

from pathlib import Path

from enterprise_generator.engine import EnterpriseDataset

_TABLES = [
    "entreprise", "filiales", "produits", "services", "canaux", "clients",
    "commandes", "lignes_commande", "factures", "paiements",
    "incidents_livraison", "sav", "retours", "avoirs",
]


def export_csv(ds: EnterpriseDataset, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in _TABLES:
        getattr(ds, name).to_csv(out_dir / f"{name}.csv", index=False)

    gt_dir = out_dir / "_ground_truth"
    gt_dir.mkdir(exist_ok=True)
    import pandas as pd
    pd.DataFrame({
        "date": ds.ground_truth["dates"],
        "regime": ds.ground_truth["regime_path"],
    }).to_csv(gt_dir / "regime.csv", index=False)

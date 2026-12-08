"""Préchauffage du cache de prévisions, SANS interface.

    python -m enterprise_ui.warmup                              # retail / realiste, 1500 jours : choix des modèles
    python -m enterprise_ui.warmup --company saas --through 600  # + points de contrôle jusqu'au jour 600
    python -m enterprise_ui.warmup --all                         # les 12 combinaisons (long)
    python -m enterprise_ui.warmup --all --through 1450 --base-revenue 125000

Le choix de la famille (porte de qualité, validation croisée) est l'étape la plus longue — plusieurs minutes
par combinaison — mais elle n'a lieu qu'une fois : le résultat va dans `.veris_cache/`, relu ensuite
instantanément par le dashboard. À lancer à l'avance (par exemple avant une démonstration, ou sur un serveur).
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enterprise_forecasting.store import ForecastStore
from enterprise_generator.engine import generate
from enterprise_ui.sim_bridge import full_feature_set
from enterprise_ui.state import BASE_REVENUE, DEFAULT_DAYS, cache_path_for, make_profile
from simulation.stream_simulator import StreamSimulator

COMPANIES = ("retail", "saas", "services", "industrie")
SCENARIOS = ("pessimiste", "realiste", "optimiste")


def warm(company: str, scenario: str, days: int, through: int, base_revenue: float = BASE_REVENUE) -> None:
    t0 = time.time()
    print(f"\n=== {company} / {scenario} / {days} jours / base {base_revenue:,.2f} ===", flush=True)
    sim = StreamSimulator(
        dataset_complet=generate(make_profile(company, scenario, days, base_revenue)),
        engine_postgres=None,
    )
    store = ForecastStore(
        full_feature_set(sim), sim.dates,
        cache_path=cache_path_for(company, scenario, days, base_revenue),
        lookahead=0,
    )
    store.set_playhead(max(through, -1))
    store.start()
    shown = set()
    while True:
        st = store.status()
        for h, v in st["horizons"].items():
            if v["state"] not in ("pending", "selecting") and h not in shown:
                shown.add(h)
                print(f"  +{h:3d} j : {v['state']:12s} famille={v['family']}  MASE={v['mase'] and round(v['mase'], 3)}  "
                      f"couverture={v['coverage'] and round(v['coverage'], 3)}", flush=True)
        if st.get("error"):
            print("  ERREUR :", st["error"]); break
        if len(shown) == len(st["horizons"]) and store._next_checkpoint_job() is None:
            break
        time.sleep(1.0)
    store.stop()
    n = {h: v["n_checkpoints"] for h, v in store.status()["horizons"].items()}
    print(f"  terminé en {time.time() - t0:.0f} s — points de contrôle stockés : {n}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--company", default="retail", choices=COMPANIES)
    ap.add_argument("--scenario", default="realiste", choices=SCENARIOS)
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS)
    ap.add_argument("--through", type=int, default=-1, help="calcule aussi les points de contrôle jusqu'à ce jour (défaut : aucun)")
    ap.add_argument("--base-revenue", type=float, default=BASE_REVENUE,
                    help=f"revenu mensuel de base (défaut : {BASE_REVENUE:,.0f})")
    ap.add_argument("--all", action="store_true", help="toutes les combinaisons type d'entreprise x scénario")
    a = ap.parse_args()
    combos = list(itertools.product(COMPANIES, SCENARIOS)) if a.all else [(a.company, a.scenario)]
    for company, scenario in combos:
        warm(company, scenario, a.days, a.through, a.base_revenue)


if __name__ == "__main__":
    main()

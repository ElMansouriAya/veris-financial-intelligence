"""CLI minimal, même esprit que scripts/run_pipeline.py.

Usage :
    python -m enterprise_generator.generate --scenario realiste --out data/enterprise_exports/retail_realiste
"""
from __future__ import annotations

import argparse

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_generator.export import export_csv
from enterprise_generator.validate import full_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["pessimiste", "realiste", "optimiste"], default="realiste")
    parser.add_argument("--type-entreprise", choices=["retail", "saas", "services", "industrie"], default="retail")
    parser.add_argument("--horizon", type=int, default=730)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/enterprise_exports/output")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    profile = EnterpriseProfile(
        type_entreprise=args.type_entreprise, scenario=args.scenario,
        horizon_simulation_jours=args.horizon, seed=args.seed,
    )
    dataset = generate(profile)

    if not args.skip_validation:
        report = full_report(dataset, profile.scenario_params)
        n_errors = sum(len(v) for v in report.values())
        if n_errors:
            for section, errs in report.items():
                for e in errs:
                    print(f"[{section}] {e}")
            raise SystemExit(f"{n_errors} erreur(s) de validation -- export annulé.")
        print("Validation OK (intégrité référentielle, contraintes §12, calibration scénario).")

    export_csv(dataset, args.out)
    print(f"Exporté vers {args.out}/")


if __name__ == "__main__":
    main()

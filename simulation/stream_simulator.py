from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
from sqlalchemy.engine import Engine

from enterprise_generator.engine import EnterpriseDataset
from enterprise_generator.persist import _insert_df, _populate_dim_date, truncate_enterprise_schema


# ── Colonnes de jointure temporelle par table ──────────────────────────────
# Une table "DYNAMIQUE" = dépend du temps (ses lignes apparaissent à une
# date donnée du calendrier) ; un filtre <= as_of_jour est appliqué pour
# garantir l'anti-fuite temporelle.
#
# Une table "STATIQUE" = dimension (ex: catalogue produits) -- l'intégralité
# de ses lignes est disponible depuis le jour 0 (elles ne "sortent" pas
# progressivement du fournisseur de données).
#
# Le premier tuple = (colonne_date, table parente FK) -- S'il y a une FK
# vers une table dynamique, on hérite de la date de cette FK plutôt que
# de filtrer sur une date inexistante (ex: ligne_commande n'a pas de date,
# mais commande en a une).

_TABLE_DATE_COLUMN: dict[str, str | None] = {
    # ── Statiques / dimensions ──
    "entreprise": None,
    "filiales": None,
    "produits": None,
    "services": None,
    "canaux": None,
    "campagnes": "date_debut",
    "clients": "date_acquisition",
    # ── Dynamiques / transactionnelles (chacune a une date native ou FK) ──
    "marketing": "date",
    "commandes": "date_commande",
    "lignes_commande": "__FK_commandes__",
    "factures": "date_facture",
    "paiements": "date_echeance",
    "incidents_livraison": "date_incident",
    "sav": "date_ouverture",
    "retours": "date_retour",
    "avoirs": "date_avoir",
}


# Nom des tables Postgres cibles (1:1 avec persist_dataset)
_ENTERPRISE_ATTR_TO_PG_TABLE: dict[str, str] = {
    "entreprise": "entreprise",
    "filiales": "filiale",
    "produits": "dim_produit",
    "services": "service",
    "canaux": "dim_canal",
    "campagnes": "dim_campagne",
    "marketing": "fait_marketing",
    "clients": "dim_client",
    "commandes": "commande",
    "lignes_commande": "ligne_commande",
    "factures": "facture",
    "paiements": "paiement",
    "incidents_livraison": "incident_livraison",
    "sav": "sav",
    "retours": "retour",
    "avoirs": "avoir",
}


def _dates_to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


@dataclass
class StreamSimulator:
    """Simule l'arrivée incrémentale des données d'entreprise au fil du temps.

    Principe de conception :
    - Le dataset de référence est GENERÉ UNE SEULE FOIS (en amont, 730j typique).
      StreamSimulator ne rejoue PAS de tirages stochastiques, il se contente
      de "débiter" le dataset pré-généré jour par jour. Cela garantit la
      reproductibilité et préserve la cohérence de toutes les jointures FK
      (commande_id / facture_id / client_id...).
    - `tronquer_a(as_of_jour)` retourne un EnterpriseDataset "muet" qui
      ne voit que le passé (<= jour_courant) ; on peut donc l'injecter tel
      quel dans enterprise_features.build_all(), enterprise_forecasting, etc.
      sans AUCUNE fuite sur le futur (discipline anti-fuite temporelle).
    - `tick()` pousse le jour suivant dans Postgres via _insert_df (append
      incrémental) -- exactement comme si on recevait un nouveau lot de
      transactions d'un ERP en fin de journée.
    - `reset()` purge tout le schéma clean.* et ramène jour_courant à -1.

    Coordonnées temporelles :
      as_of_jour   = index 0-based dans dates (0 = premier jour simulé)
      jour_courant = dernier jour qui a été committé dans Postgres via tick()
      L'état initial : jour_courant = -1 → aucun tick exécuté, base vide.
    """

    dataset_complet: EnterpriseDataset
    engine_postgres: Engine

    dates: pd.DatetimeIndex = field(init=False)
    n_dates: int = field(init=False)
    jour_courant: int = field(init=False)
    _cache_tables_with_date: dict[str, pd.DataFrame] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        dates_arr = self.dataset_complet.ground_truth.get("dates")
        if dates_arr is None or len(dates_arr) == 0:
            raise ValueError(
                "dataset_complet.ground_truth['dates'] est vide. "
                "StreamSimulator exige un dataset DÉJÀ généré avec ground_truth."
            )
        self.dates = pd.DatetimeIndex(pd.to_datetime(dates_arr))
        self.n_dates = len(self.dates)
        self.jour_courant = -1

        # Pré-calcul des DataFrames avec une colonne `_date_evt` normalisée
        # (datetime) pour les tables dynamiques. Évite de re-convertir les
        # dates à chaque tick/tronquer_a call.
        for attr_name, date_spec in _TABLE_DATE_COLUMN.items():
            if date_spec is None:
                continue
            df = getattr(self.dataset_complet, attr_name)
            if df.empty:
                self._cache_tables_with_date[attr_name] = df.copy()
                continue
            if date_spec.startswith("__FK_"):
                fk_table = date_spec[len("__FK_"):-2]
                parent_df = getattr(self.dataset_complet, fk_table)
                parent_date_col = _TABLE_DATE_COLUMN[fk_table]
                merged = df.merge(
                    parent_df[["commande_id" if fk_table == "commandes" else f"{fk_table[:-1]}_id", parent_date_col]].rename(
                        columns={parent_date_col: "_date_evt"}
                    ),
                    left_on=f"{fk_table[:-1]}_id",
                    right_on="commande_id" if fk_table == "commandes" else f"{fk_table[:-1]}_id",
                    how="left",
                )
                merged["_date_evt"] = _dates_to_datetime(merged["_date_evt"])
                self._cache_tables_with_date[attr_name] = merged.drop(
                    columns=[f"{fk_table[:-1]}_id_y"], errors="ignore"
                )
            else:
                cached = df.copy()
                cached["_date_evt"] = _dates_to_datetime(cached[date_spec])
                self._cache_tables_with_date[attr_name] = cached

    # ──────────────────────────── #1 tronquer_a ────────────────────────────

    def tronquer_a(self, as_of_jour: int) -> EnterpriseDataset:
        """Retourne un EnterpriseDataset qui ne contient QUE les données
        observables jusqu'au jour `as_of_jour` (0-based). Garantit
        l'absence absolue de fuite sur le futur.

        Contraintes d'usage : 0 <= as_of_jour < self.n_dates.

        Règles de filtrage par type de table :
        - STATIQUES (entreprise, filiales, produits, services, canaux) :
          intégralité conservée (les référentiels existent dès t=0)
        - DATE d'ACQUISITION (campagnes, clients) : lignes dont la date
          native <= as_of_jour (un client acquis au jour 100 n'existe
          pas aux yeux d'un processus au jour 50)
        - TRANSACTIONNELLES (commandes, factures, paiements…) : idem,
          ligne par ligne sur leur colonne de date native, ou via FK
          (lignes_commande hérite de la date de la commande).
        """
        if as_of_jour < 0 or as_of_jour >= self.n_dates:
            raise IndexError(
                f"as_of_jour={as_of_jour} hors limites [0, {self.n_dates - 1}]"
            )
        cutoff = self.dates[as_of_jour].normalize()

        def _filtered(attr_name: str) -> pd.DataFrame:
            spec = _TABLE_DATE_COLUMN[attr_name]
            if spec is None:
                return getattr(self.dataset_complet, attr_name).copy()
            cached = self._cache_tables_with_date[attr_name]
            if cached.empty:
                return cached.copy()
            mask = cached["_date_evt"].dt.normalize() <= cutoff
            out = cached.loc[mask].copy()
            out.drop(columns=["_date_evt"], inplace=True, errors="ignore")
            # Nettoyer aussi la colonne FK dupliquée d'un éventuel merge
            for c in list(out.columns):
                if c in {"commande_id_x"}:
                    out.rename(columns={"commande_id_x": "commande_id"}, inplace=True)
            return out

        # ground_truth tronqué à la période observée
        gt = dict(self.dataset_complet.ground_truth)
        gt["dates"] = self.dates[: as_of_jour + 1]
        regime_path = gt.get("regime_path")
        if regime_path is not None:
            gt["regime_path"] = regime_path[: as_of_jour + 1]

        return EnterpriseDataset(
            entreprise=self.dataset_complet.entreprise.copy(),
            filiales=self.dataset_complet.filiales.copy(),
            produits=self.dataset_complet.produits.copy(),
            services=self.dataset_complet.services.copy(),
            canaux=self.dataset_complet.canaux.copy(),
            campagnes=_filtered("campagnes"),
            marketing=_filtered("marketing"),
            clients=_filtered("clients"),
            commandes=_filtered("commandes"),
            lignes_commande=_filtered("lignes_commande"),
            factures=_filtered("factures"),
            paiements=_filtered("paiements"),
            incidents_livraison=_filtered("incidents_livraison"),
            sav=_filtered("sav"),
            retours=_filtered("retours"),
            avoirs=_filtered("avoirs"),
            ground_truth=gt,
        )

    # ──────────────────────────── #2 tick ──────────────────────────────────

    def tick(self) -> dict:
        """Avance d'UN SEUL jour calendaire. Persiste en base uniquement
        les nouvelles lignes apparues ce jour-là (insert incrémental, pas
        de doublon puisque chaque tuple transactionnel porte une date).

        Retour : dict décrivant le commit effectué
            {"jour_index": int, "date": str, "insere_par_table": dict[str, int],
             "total_insere": int}
        Side-effect : self.jour_courant += 1
        Raises : StopIteration si on a déjà épuisé toutes les dates.
        """
        next_jour = self.jour_courant + 1
        if next_jour >= self.n_dates:
            raise StopIteration(
                f"StreamSimulator a épuisé les {self.n_dates} jours du dataset."
            )
        cutoff = self.dates[next_jour].normalize()
        insere_par_table: dict[str, int] = {}

        # Premier tick (jour_courant = -1 → 0) : on doit d'abord écrire
        # toutes les dimensions STatiques + dim_date jusqu'à cutoff.
        if self.jour_courant == -1:
            _populate_dim_date(self.engine_postgres, self.dates[: next_jour + 1])
            for attr_name in ("entreprise", "filiales", "produits", "services", "canaux"):
                pg_table = _ENTERPRISE_ATTR_TO_PG_TABLE[attr_name]
                df = getattr(self.dataset_complet, attr_name)
                _insert_df(self.engine_postgres, df, pg_table)
                insere_par_table[pg_table] = int(len(df))
        else:
            # Étendre dim_date d'1 jour (il y a en général 1 ligne/j)
            _populate_dim_date(self.engine_postgres, self.dates[next_jour: next_jour + 1])

        # ── Tables dynamiques : 1 ligne par événement au jour T ──
        for attr_name, spec in _TABLE_DATE_COLUMN.items():
            if spec is None or attr_name in {"entreprise", "filiales", "produits", "services", "canaux"}:
                continue
            pg_table = _ENTERPRISE_ATTR_TO_PG_TABLE[attr_name]
            cached = self._cache_tables_with_date.get(attr_name)
            if cached is None or cached.empty:
                insere_par_table[pg_table] = 0
                continue
            mask = cached["_date_evt"].dt.normalize() == cutoff
            df_today = cached.loc[mask].copy()
            if df_today.empty:
                insere_par_table[pg_table] = 0
                continue
            df_today.drop(columns=["_date_evt"], inplace=True, errors="ignore")
            # Nettoyer colonnes FK renommées par merge (lignes_commande)
            if "commande_id_x" in df_today.columns and "commande_id_y" not in df_today.columns:
                pass  # déjà OK
            if "commande_id_x" in df_today.columns:
                df_today.drop(columns=[c for c in df_today.columns if c.endswith("_y")], inplace=True, errors="ignore")
                df_today.rename(columns={"commande_id_x": "commande_id"}, inplace=True)

            # fait_marketing a besoin de colonnes supplémentaires (persist.py compatibilité)
            extra_cols: Optional[dict] = None
            if attr_name == "marketing":
                extra_cols = {"campagne_id": None, "impressions": None, "clics": None,
                              "leads": None, "conversions": None}

            _insert_df(self.engine_postgres, df_today, pg_table, extra_cols=extra_cols)
            insere_par_table[pg_table] = int(len(df_today))

        self.jour_courant = next_jour
        total = int(sum(insere_par_table.values()))
        return {
            "jour_index": next_jour,
            "date": str(cutoff.date()),
            "insere_par_table": insere_par_table,
            "total_insere": total,
        }

    # ──────────────────────────── #3 reset ─────────────────────────────────

    def reset(self) -> None:
        """Réinitialise l'état : TRUNCATE clean.* (enfants avant parents,
        via `truncate_enterprise_schema`), et ramène jour_courant à -1.
        Appel typique : avant un nouveau scénario de backtest."""
        truncate_enterprise_schema(self.engine_postgres)
        self.jour_courant = -1

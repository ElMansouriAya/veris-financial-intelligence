"""Magasin de prévisions précalculées + travailleur d'arrière-plan.

Rôle : calculer les points de contrôle (voir precompute.py) EN AVANCE du curseur
de simulation, les stocker sur disque (SQLite, relu instantanément au
redémarrage) et les servir au dashboard par simple lecture.

Ordre de travail du thread :
  1. points de contrôle manquants des horizons déjà « choisis », jusqu'à
     `playhead + lookahead` (on reste devant le curseur sans tout calculer) ;
  2. sinon, choix de la famille (porte O-01) pour l'horizon suivant ;
  3. sinon, attente.
Ainsi la 1re prévision réelle apparaît dès qu'UN horizon est choisi, au lieu
d'attendre que les quatre le soient.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from enterprise_features.build import FeatureSet
from enterprise_forecasting import precompute as P
from enterprise_forecasting.data import load_total_ca_series
from forecasting.baseline import naive_in_sample_mae

log = logging.getLogger("veris.forecast_store")

# Un point GradientBoosting coûte ~18 s (mesuré, 1 cœur) : points mensuels pour lui.
STRIDE_BY_FAMILY = {"lightgbm": 7, "xgboost": 7, "gradient_boosting": 28}
MIN_MATURED_FOR_METRICS = 8       # en dessous, une couverture/MASE « réalisée » n'a aucune valeur statistique
SELECTION_PRIORITY = (30, 60, 90, 180, 270)       # 30 j est l'horizon affiché par défaut


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class ForecastReadModel:
    """Partie LECTURE du magasin : sélections, points de contrôle, prédictions quotidiennes, métriques réalisées.
    Partagée par le travailleur (ForecastStore, qui calcule) et par ForecastReader (API, qui ne fait que lire)."""

    # attributs attendus : _lock, _points, _sorted_days, _selection, _date_index, dates, horizons

    def is_served(self, h: int) -> bool:
        sel = self._selection.get(h)
        return bool(sel and sel.get("passed_gate") and sel.get("family"))


    def latest(self, h: int, day: int) -> Optional[Dict[str, Any]]:
        """Dernier point de contrôle utilisable dont le jour d <= day."""
        with self._lock:
            days = self._sorted_days.get(h, [])
            i = bisect_right(days, day)
            while i > 0:
                rec = self._points[h][days[i - 1]]
                if not rec.get("failed"):
                    return dict(rec, day_index=days[i - 1])
                i -= 1
        return None


    def rolling(self, h: int, day: int) -> Dict[int, Dict[str, float]]:
        """Prédictions « jour par jour » du modèle d'horizon h, vues du jour `day` :
        {jour_cible: quantiles}. Chaque jour d'origine o <= day a UNE prédiction (pour le jour o + h),
        faite par le point de contrôle le plus récent <= o. Rien n'est lu au-delà de `day`."""
        out: Dict[int, Tuple[int, Dict[str, float]]] = {}
        with self._lock:
            for d, rec in sorted(self._points.get(h, {}).items()):
                if rec.get("failed") or d > day:
                    continue
                origins = rec.get("origins") or [dict(rec, date=None)]
                for o in origins:
                    oday = self._date_index.get(o["date"]) if o.get("date") else d
                    if oday is None or oday > day or oday < d:
                        continue
                    prev = out.get(oday)
                    if prev is None or d >= prev[0]:          # le point de contrôle le plus récent l'emporte
                        out[oday] = (d, {k: o[k] for k in P.QUANTILE_KEYS})
        return {oday + h: (dq[1]) for oday, dq in out.items()}


    def matured(self, h: int, day: int) -> List[Dict[str, Any]]:
        """Prédictions dont le jour cible est déjà passé au jour `day` (une par jour mûr)."""
        pred = self.rolling(h, day)
        return [dict(q, target_day=t) for t, q in sorted(pred.items()) if t <= day]


    def realized_metrics(self, h: int, day: int, daily_ca: Sequence[float], max_points: int = 120) -> Dict[str, Any]:
        """MASE et couverture 90 % RÉALISÉS sur les jours mûrs : prédiction faite h jours plus tôt
        vs CA réellement observé. Aucun entraînement : c'est la mesure hors-échantillon la plus honnête."""
        pts = self.matured(h, day)[-max_points:]
        if len(pts) < MIN_MATURED_FOR_METRICS:
            return {"mase": None, "coverage": None, "n": len(pts)}
        arr = np.asarray(daily_ca, dtype=float)
        scale = naive_in_sample_mae(pd.Series(arr[: day + 1]))
        errs = [abs(arr[r["target_day"]] - r["p50"]) for r in pts]
        hits = [r["p05"] <= arr[r["target_day"]] <= r["p95"] for r in pts]
        mase = float(np.mean(errs) / scale) if scale and scale > 0 else None
        return {"mase": mase, "coverage": float(np.mean(hits)), "n": len(pts)}


class ForecastStore(ForecastReadModel):
    def __init__(
        self,
        fs_full: FeatureSet,
        dates: pd.DatetimeIndex,
        cache_path: Optional[Path] = None,
        horizons: Sequence[int] = P.DASHBOARD_HORIZONS,
        selection_days: int = P.SELECTION_DAYS,
        lookahead: int = 150,
        family_override: Optional[Dict[int, str]] = None,
    ):
        self.fs = fs_full
        self.dates = pd.DatetimeIndex(dates).normalize()
        self.n_days = len(self.dates)
        self._date_index = {str(d.date()): i for i, d in enumerate(self.dates)}
        self.horizons = tuple(h for h in SELECTION_PRIORITY if h in set(horizons)) + \
            tuple(h for h in horizons if h not in SELECTION_PRIORITY)
        self.selection_days = selection_days
        self.lookahead = lookahead
        self.family_override = family_override or {}
        self.forced_stride = _env_int("VERIS_CHECKPOINT_EVERY", 0)

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._playhead = -1
        self._selection: Dict[int, Dict[str, Any]] = {}
        self._selecting: Optional[int] = None
        self._selecting_since: Optional[float] = None
        self._selection_durations: List[float] = []
        self._priority_horizon: Optional[int] = None
        self._points: Dict[int, Dict[int, Dict[str, Any]]] = {h: {} for h in self.horizons}
        self._sorted_days: Dict[int, List[int]] = {h: [] for h in self.horizons}
        self.error: Optional[str] = None
        self.ca = self._calendar_ca()
        self.last_checkpoint_seconds: Optional[float] = None

        self._db: Optional[sqlite3.Connection] = None
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(cache_path), check_same_thread=False)
            self._db.executescript(
                "CREATE TABLE IF NOT EXISTS selection(horizon INTEGER PRIMARY KEY, payload TEXT);"
                "CREATE TABLE IF NOT EXISTS checkpoints(horizon INTEGER, day INTEGER, payload TEXT, PRIMARY KEY(horizon, day));"
                "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);"
            )
            self._write_meta()
            self._load_from_disk()

    # ── persistance ────────────────────────────────────────────────────
    def _calendar_ca(self) -> np.ndarray:
        """CA réel, aligné sur le calendrier de simulation (jour sans paiement = 0)."""
        serie = load_total_ca_series(self.fs).astype(float)
        serie.index = pd.DatetimeIndex(serie.index).normalize()
        return serie.groupby(level=0).sum().reindex(self.dates, fill_value=0.0).to_numpy()

    def _write_meta(self) -> None:
        """Calendrier + CA réel dans le cache : l'API peut ainsi répondre en lecture seule, sans regénérer les données."""
        assert self._db is not None
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('dates', ?)", (json.dumps([str(d.date()) for d in self.dates]),))
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('ca', ?)", (json.dumps([round(float(v), 2) for v in self.ca]),))
            self._db.commit()

    def _load_from_disk(self) -> None:
        assert self._db is not None
        for h, payload in self._db.execute("SELECT horizon, payload FROM selection").fetchall():
            if h not in self._points:
                continue
            previous = json.loads(payload)
            selection = P.revalidate_cached_selection(previous, h)
            if selection is None:
                self._db.execute("DELETE FROM selection WHERE horizon = ?", (h,))
                self._db.execute("DELETE FROM checkpoints WHERE horizon = ?", (h,))
                continue
            if (previous.get("family"), previous.get("passed_gate")) != (
                selection.get("family"), selection.get("passed_gate")
            ):
                self._db.execute("DELETE FROM checkpoints WHERE horizon = ?", (h,))
            if selection != previous:
                self._db.execute("UPDATE selection SET payload = ? WHERE horizon = ?",
                                 (json.dumps(selection), h))
            self._selection[h] = selection
        # Ancien format (une seule prédiction par point de contrôle) : on les écarte pour qu'ils soient
        # recalculés avec une prédiction par jour. Le choix des familles (coûteux) est conservé.
        self._db.execute("DELETE FROM checkpoints WHERE payload NOT LIKE '%\"origins\"%' AND payload NOT LIKE '%\"failed\"%'")
        self._db.commit()
        for h, d, payload in self._db.execute("SELECT horizon, day, payload FROM checkpoints ORDER BY day"):
            if h in self._points:
                self._points[h][d] = json.loads(payload)
                self._sorted_days[h].append(d)

    def _save_selection(self, h: int, sel: Dict[str, Any]) -> None:
        if self._db is not None:
            with self._lock:
                self._db.execute("INSERT OR REPLACE INTO selection VALUES (?, ?)", (h, json.dumps(sel)))
                self._db.commit()

    def _save_point(self, h: int, d: int, rec: Dict[str, Any]) -> None:
        if self._db is not None:
            with self._lock:
                self._db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?)", (h, d, json.dumps(rec)))
                self._db.commit()

    # ── cycle de vie ───────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="veris-forecast-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def set_playhead(self, day: int) -> None:
        self._playhead = int(day)

    # ── règles de calendrier ───────────────────────────────────────────
    def stride_for(self, h: int) -> int:
        if self.forced_stride > 0:
            return self.forced_stride
        fam = (self._selection.get(h) or {}).get("family") or "lightgbm"
        return STRIDE_BY_FAMILY.get(fam, 7)

    def grid(self, h: int) -> List[int]:
        return P.checkpoint_days(self.fs, h, self.n_days, every=self.stride_for(h))

    def _next_checkpoint_job(self) -> Optional[Tuple[int, int]]:
        """Prochain point de contrôle à calculer.

        Priorité 1 : la FENÊTRE dont l'affichage a besoin (les points qui couvrent les `h` derniers jours d'origine
        avant le curseur) — sinon, après un saut en avant, on recalculerait tout depuis le premier point avant de
        pouvoir afficher quoi que ce soit. Priorité 2 : le reste, par jour croissant, jusqu'à playhead + lookahead."""
        limit = self._playhead + self.lookahead
        best: Optional[Tuple[int, int]] = None
        best_key: Optional[Tuple[int, int]] = None
        for h in self.horizons:
            if not self.is_served(h):
                continue
            window_start = self._playhead - h - self.stride_for(h) + 2
            for d in self.grid(h):
                if d > limit:
                    break
                if d in self._points[h]:
                    continue
                key = (0 if window_start <= d <= self._playhead else 1, d)
                if best_key is None or key < best_key:
                    best, best_key = (h, d), key
        return best

    def prioritize(self, h: int) -> None:
        """L'horizon regardé par l'utilisateur passe en tête de la file de sélection (prochaine sélection, sans interrompre celle en cours)."""
        self._priority_horizon = int(h)

    def _next_selection_horizon(self) -> Optional[int]:
        if self._priority_horizon in self.horizons and self._priority_horizon not in self._selection:
            return self._priority_horizon
        for h in self.horizons:
            if h not in self._selection:
                return h
        return None

    # ── travailleur ────────────────────────────────────────────────────
    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                job = self._next_checkpoint_job()
                if job is not None:
                    self._do_checkpoint(*job)
                    continue
                h = self._next_selection_horizon()
                if h is not None:
                    self._do_selection(h)
                    continue
                self._stop.wait(0.5)
        except Exception as exc:  # noqa: BLE001 — remonté à l'UI, ne tue pas le serveur
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("forecast worker crashed")

    def _do_selection(self, h: int) -> None:
        self._selecting = h
        self._selecting_since = time.time()
        try:
            end_day = min(self.n_days - 1, max(self.selection_days, P.min_checkpoint_day(self.fs, h) + 60))
            if h in self.family_override:
                sel = {"horizon": h, "status": "SERVED", "family": self.family_override[h], "passed_gate": True,
                       "mase": None, "coverage": None, "selected_on_days_through": str(self.dates[end_day].date()),
                       "comparison": {}, "override": True}
            elif P.min_checkpoint_day(self.fs, h) > self.n_days - 1:
                sel = {"horizon": h, "status": "INSUFFICIENT_DATA", "family": None, "passed_gate": False}
            else:
                sel = P.select_family(self.fs, self.dates[end_day], h)
                if sel.get("comparison"):
                    sel["gate_policy"] = P.gate_policy(h)
            sel["selected_at_day_index"] = int(end_day)
            with self._lock:
                self._selection[h] = sel
            self._save_selection(h, sel)
            if not sel.get("override") and sel.get("status") != "INSUFFICIENT_DATA":
                self._selection_durations.append(time.time() - (self._selecting_since or time.time()))
        finally:
            self._selecting = None
            self._selecting_since = None

    def _do_checkpoint(self, h: int, d: int) -> None:
        fam = self._selection[h]["family"]
        t0 = time.time()
        rec = P.train_checkpoint(self.fs, self.dates[d], h, fam, n_origins=self.stride_for(h))
        self.last_checkpoint_seconds = time.time() - t0
        if rec is None:                       # pas assez de lignes : on note l'échec pour ne pas boucler
            rec = {"failed": True, "horizon": h, "family": fam}
        with self._lock:
            self._points[h][d] = rec
            if d not in self._sorted_days[h]:
                self._sorted_days[h].append(d)
                self._sorted_days[h].sort()
        self._save_point(h, d, rec)

    # ── lecture (utilisée par le dashboard) ────────────────────────────
    def status(self) -> Dict[str, Any]:
        with self._lock:
            out: Dict[str, Any] = {}
            for h in self.horizons:
                sel = self._selection.get(h)
                if sel is None:
                    state = "selecting" if self._selecting == h else "pending"
                elif sel.get("status") == "INSUFFICIENT_DATA":
                    state = "insufficient"
                elif not sel.get("passed_gate"):
                    state = "gate_failed"
                else:
                    state = "serving"
                grid = self.grid(h) if (sel and sel.get("passed_gate")) else []
                done = sum(1 for d in grid if d in self._points[h] and d <= self._playhead + self.lookahead)
                out[h] = {"state": state, "family": (sel or {}).get("family"),
                          "mase": (sel or {}).get("mase"), "coverage": (sel or {}).get("coverage"),
                          "n_checkpoints": len(self._sorted_days[h]), "first_day": (grid[0] if grid else None),
                          "ready_ahead": done}
            avg = (sum(self._selection_durations) / len(self._selection_durations)) if self._selection_durations else None
            return {"horizons": out, "selecting": self._selecting, "error": self.error,
                    "selecting_elapsed": (time.time() - self._selecting_since) if self._selecting_since else None,
                    "avg_selection_seconds": avg,
                    "remaining_horizons": sum(1 for h in self.horizons if h not in self._selection),
                    "alive": bool(self._thread and self._thread.is_alive()),
                    "last_checkpoint_seconds": self.last_checkpoint_seconds}


class CacheWithoutCalendar(Exception):
    """Le cache existe mais a été créé par une version antérieure : il ne contient pas le calendrier / le CA réel."""


class ForecastReader(ForecastReadModel):
    """Lecture SEULE d'un cache de prévisions (API, chat) : aucun calcul, aucune génération de données.

    Ouvre le fichier SQLite en lecture seule ; peut être utilisé pendant que le dashboard ou le préchauffage
    écrivent dans le même cache. `reload_if_changed()` relit le fichier s'il a été modifié."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        self._lock = threading.RLock()
        self._mtime = 0.0
        self._load()

    def _load(self) -> None:
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
        try:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            meta = dict(db.execute("SELECT key, value FROM meta")) if "meta" in tables else {}
            if "dates" not in meta or "ca" not in meta:
                raise CacheWithoutCalendar(str(self.path))
            dates = pd.DatetimeIndex(json.loads(meta["dates"])).normalize()
            selection = {h: json.loads(p) for h, p in db.execute("SELECT horizon, payload FROM selection")}
            rows = list(db.execute("SELECT horizon, day, payload FROM checkpoints ORDER BY day"))
        finally:
            db.close()
        with self._lock:
            self.dates = dates
            self.n_days = len(dates)
            self._date_index = {str(d.date()): i for i, d in enumerate(dates)}
            self.ca = np.asarray(json.loads(meta["ca"]), dtype=float)
            self._selection = selection
            self.horizons = tuple(h for h in SELECTION_PRIORITY if h in selection) + \
                tuple(sorted(h for h in selection if h not in SELECTION_PRIORITY))
            self._points = {h: {} for h in self.horizons}
            self._sorted_days = {h: [] for h in self.horizons}
            for h, d, payload in rows:
                rec = json.loads(payload)
                if h in self._points and (rec.get("failed") or "origins" in rec):     # ancien format ignoré (lecture seule)
                    self._points[h][d] = rec
                    self._sorted_days[h].append(d)
            self._mtime = self.path.stat().st_mtime

    def reload_if_changed(self) -> bool:
        try:
            if self.path.stat().st_mtime > self._mtime:
                self._load()
                return True
        except FileNotFoundError:
            pass
        return False

    def day_for_date(self, date: str) -> Optional[int]:
        return self._date_index.get(str(pd.Timestamp(date).date()))

    def status(self) -> Dict[str, Any]:
        out: Dict[int, Dict[str, Any]] = {}
        with self._lock:
            for h in self.horizons:
                sel = self._selection.get(h) or {}
                if sel.get("status") == "INSUFFICIENT_DATA":
                    state = "insufficient"
                elif not sel.get("passed_gate"):
                    state = "gate_failed"
                else:
                    state = "serving"
                days = self._sorted_days.get(h, [])
                out[h] = {"state": state, "family": sel.get("family"), "selection_mase": sel.get("mase"),
                          "selection_coverage": sel.get("coverage"), "n_checkpoints": len(days),
                          "first_checkpoint_day": days[0] if days else None,
                          "last_checkpoint_day": days[-1] if days else None}
        return {"horizons": out, "n_days": self.n_days}

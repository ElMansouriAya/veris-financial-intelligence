"""Vérifie que la livraison est installée EXACTEMENT comme prévu.

    python -m enterprise_ui.check_install          # contrôle (ne modifie rien)
    python -m enterprise_ui.check_install --fix    # supprime en plus le(s) fichier(s) périmé(s) connu(s)

Compare chaque fichier livré avec son empreinte SHA-256 (fichier `install_manifest.json`) et signale :
  * les fichiers MANQUANTS ou DIFFÉRENTS (ancienne version, modification locale, décompression partielle) ;
  * les fichiers PÉRIMÉS d'une livraison précédente qui perturbent l'affichage (le zip ne peut pas les supprimer) ;
  * les CSS/JS inconnus dans enterprise_ui/assets (Dash charge TOUT ce qu'il y trouve) ;
  * une copie en double du dossier (décompression au mauvais endroit).
N'utilise que la bibliothèque standard : il fonctionne même si les dépendances ne sont pas installées.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).with_name("install_manifest.json")

# Fichiers d'une livraison PRÉCÉDENTE qui doivent disparaître. Dash charge les CSS de assets/ par ordre alphabétique :
# l'ancien `style.css` passe APRÈS `10_style.css` et en écrase les règles.
STALE_FILES = ("enterprise_ui/assets/style.css",)
TEXT_SUFFIXES = {".py", ".css", ".md", ".txt", ".json", ".svg"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "env", "site-packages", "__pycache__", ".veris_cache"}


def sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")        # fins de ligne Windows/Linux : pas de faux écart
    return hashlib.sha256(data).hexdigest()


def build_manifest(root: Path, files: List[str]) -> Dict[str, Any]:
    return {"files": {f: sha256(root / f) for f in sorted(files)}}


def _nested_copies(root: Path) -> List[str]:
    """Autres exemplaires de enterprise_ui/app.py dans l'arborescence (décompression dans un sous-dossier)."""
    found: List[str] = []
    for p in root.rglob("app.py"):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or len(rel.parts) > 5:
            continue
        if p.parent.name == "enterprise_ui" and rel.as_posix() != "enterprise_ui/app.py":
            found.append(rel.as_posix())
    return sorted(found)


def check(root: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    expected: Dict[str, str] = manifest["files"]
    missing, different, ok = [], [], 0
    for rel, digest in expected.items():
        p = root / rel
        if not p.exists():
            missing.append(rel)
        elif sha256(p) != digest:
            different.append(rel)
        else:
            ok += 1
    stale = [s for s in STALE_FILES if (root / s).exists()]
    assets = root / "enterprise_ui" / "assets"
    unknown_assets: List[str] = []
    if assets.exists():
        for p in sorted(assets.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and p.suffix.lower() in (".css", ".js") and rel not in expected and rel not in STALE_FILES:
                unknown_assets.append(rel)
    version = None
    app = root / "enterprise_ui" / "app.py"
    if app.exists():
        m = re.search(r'^UI_VERSION\s*=\s*"([^"]+)"', app.read_text(encoding="utf-8", errors="ignore"), re.M)
        version = m.group(1) if m else None
    return {"root_ok": (root / "main.py").exists() and (root / "enterprise_ui").is_dir(), "ok": ok, "total": len(expected),
            "missing": missing, "different": different, "stale": stale, "unknown_assets": unknown_assets,
            "nested_copies": _nested_copies(root), "version": version}


def is_clean(rep: Dict[str, Any]) -> bool:
    return bool(rep["root_ok"] and not (rep["missing"] or rep["different"] or rep["stale"] or rep["unknown_assets"] or rep["nested_copies"]))


def fix(root: Path, rep: Dict[str, Any]) -> List[str]:
    """Supprime UNIQUEMENT les fichiers périmés connus (STALE_FILES). Rien d'autre n'est jamais supprimé."""
    removed = []
    for rel in rep["stale"]:
        (root / rel).unlink()
        removed.append(rel)
    return removed


def _lines(items: List[str], fmt: str, limit: int = 5) -> List[str]:
    """Une ligne par élément, mais au plus `limit` : au-delà, un résumé (une extraction ratée liste des dizaines de fichiers)."""
    out = [fmt.format(rel=rel) for rel in items[:limit]]
    if len(items) > limit:
        out.append(f"       ... and {len(items) - limit} more")
    return out


def render(rep: Dict[str, Any], root: Path) -> str:
    L = [f"\nVERIS — installation check\n  project root: {root}", "-" * 72]
    if not rep["root_ok"]:
        L += ["[FAIL] this folder does not look like the project root (main.py / enterprise_ui missing).",
              "       Run this command from the folder that contains main.py."]
    # L'erreur la plus fréquente d'abord : extraction dans un sous-dossier (l'Explorateur crée un dossier du nom du zip)
    if rep["nested_copies"]:
        L.append("[FAIL] the archive was extracted in a SUB-FOLDER, not at the project root:")
        L += [f"       found: {rel}" for rel in rep["nested_copies"][:3]]
        L.append("       -> move the CONTENT of that folder (api, enterprise_ui, tests, main.py ...) into the project root,")
        L.append("          overwrite when asked, then delete the empty sub-folder and run this check again.")
    L.append(f"[{'OK  ' if rep['ok'] == rep['total'] else 'FAIL'}] {rep['ok']}/{rep['total']} delivered files are identical to the delivered version"
             + (f"   (UI version {rep['version']})" if rep["version"] else ""))
    L += _lines(rep["missing"], "[FAIL] missing: {rel}")
    L += _lines(rep["different"], "[FAIL] differs: {rel}  (an older version, or a local edit)")
    L += [f"[FAIL] stale file from an earlier delivery: {rel}  -> it overrides the new style. Delete it (or run with --fix)"
          for rel in rep["stale"]]
    L += _lines(rep["unknown_assets"], "[WARN] unknown stylesheet/script: {rel}  -> Dash loads everything in assets/; delete it if it is not yours")
    L.append("-" * 72)
    L.append("Installation is exact." if is_clean(rep) else "Installation is NOT exact: fix the items above, then run this check again.")
    if rep["different"] and not rep["nested_copies"]:
        L.append("Note: files you edited yourself after the delivery are reported as 'differs'; the archive overwrites them. Back them up first.")
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not MANIFEST_PATH.exists():
        print("install_manifest.json not found: the archive was not extracted at the project root.")
        return 2
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rep = check(ROOT, manifest)
    if "--fix" in argv:
        removed = fix(ROOT, rep)
        for rel in removed:
            print(f"removed: {rel}")
        rep = check(ROOT, manifest)
    print(render(rep, ROOT))
    return 0 if is_clean(rep) else 1


if __name__ == "__main__":
    sys.exit(main())

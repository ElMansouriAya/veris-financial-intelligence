"""L'outil de contrôle d'installation détecte chaque erreur de décompression réaliste, et ne supprime que le reliquat connu."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from enterprise_ui import check_install as CI


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    for rel, text in {
        "main.py": "app = 1\n",
        "enterprise_ui/app.py": 'UI_VERSION = "5.3"\nx = 1\n',
        "enterprise_ui/assets/10_style.css": "body{}\n",
        "enterprise_ui/assets/00_bootstrap.min.css": "a{}\n",
        "api/model_forecast.py": "r = 1\n",
    }.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    return root


FILES = ["main.py", "enterprise_ui/app.py", "enterprise_ui/assets/10_style.css", "enterprise_ui/assets/00_bootstrap.min.css", "api/model_forecast.py"]


def test_a_correct_installation_is_reported_exact(tmp_path):
    root = _project(tmp_path)
    rep = CI.check(root, CI.build_manifest(root, FILES))
    assert CI.is_clean(rep) and rep["ok"] == rep["total"] == 5 and rep["version"] == "5.3"
    assert "Installation is exact." in CI.render(rep, root)


def test_the_stale_style_file_of_the_first_delivery_is_detected_and_removed_only_by_fix(tmp_path):
    root = _project(tmp_path)
    man = CI.build_manifest(root, FILES)
    (root / "enterprise_ui/assets/style.css").write_text("body{background:red}\n")
    rep = CI.check(root, man)
    assert rep["stale"] == ["enterprise_ui/assets/style.css"] and not CI.is_clean(rep)
    assert "overrides the new style" in CI.render(rep, root)
    assert (root / "enterprise_ui/assets/style.css").exists()                         # le contrôle seul ne supprime rien
    assert CI.fix(root, rep) == ["enterprise_ui/assets/style.css"]
    assert not (root / "enterprise_ui/assets/style.css").exists()
    assert CI.is_clean(CI.check(root, man))


def test_fix_never_deletes_anything_but_the_known_stale_file(tmp_path):
    root = _project(tmp_path)
    man = CI.build_manifest(root, FILES)
    (root / "enterprise_ui/assets/mine.css").write_text("x{}\n")
    (root / "notes.txt").write_text("keep me\n")
    rep = CI.check(root, man)
    assert rep["unknown_assets"] == ["enterprise_ui/assets/mine.css"] and not CI.is_clean(rep)
    assert CI.fix(root, rep) == []
    assert (root / "enterprise_ui/assets/mine.css").exists() and (root / "notes.txt").exists()


def test_old_version_missing_and_partial_extraction_are_detected(tmp_path):
    root = _project(tmp_path)
    man = CI.build_manifest(root, FILES)
    (root / "enterprise_ui/app.py").write_text('UI_VERSION = "5.1"\nx = 1\n')
    (root / "api/model_forecast.py").unlink()
    rep = CI.check(root, man)
    assert rep["different"] == ["enterprise_ui/app.py"] and rep["missing"] == ["api/model_forecast.py"] and rep["version"] == "5.1"
    out = CI.render(rep, root)
    assert "differs: enterprise_ui/app.py" in out and "missing: api/model_forecast.py" in out and "NOT exact" in out


def test_windows_line_endings_are_not_a_false_alarm(tmp_path):
    root = _project(tmp_path)
    man = CI.build_manifest(root, FILES)
    p = root / "enterprise_ui/app.py"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert CI.is_clean(CI.check(root, man))


def test_a_second_copy_in_the_wrong_place_is_detected(tmp_path):
    root = _project(tmp_path)
    man = CI.build_manifest(root, FILES)
    nested = root / "veris_ui_update_v9" / "enterprise_ui"
    nested.mkdir(parents=True)
    (nested / "app.py").write_text("x = 1\n")
    rep = CI.check(root, man)
    assert rep["nested_copies"] == ["veris_ui_update_v9/enterprise_ui/app.py"] and not CI.is_clean(rep)
    out = CI.render(rep, root)
    assert "SUB-FOLDER" in out and "move the CONTENT" in out


def test_wrong_root_is_reported(tmp_path):
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    rep = CI.check(empty, {"files": {"main.py": "x"}})
    assert rep["root_ok"] is False and "project root" in CI.render(rep, empty)


def test_main_returns_nonzero_when_not_exact_and_fix_makes_it_zero(tmp_path, monkeypatch, capsys):
    root = _project(tmp_path)
    mp = tmp_path / "install_manifest.json"
    mp.write_text(json.dumps(CI.build_manifest(root, FILES)))
    (root / "enterprise_ui/assets/style.css").write_text("x{}\n")
    monkeypatch.setattr(CI, "ROOT", root)
    monkeypatch.setattr(CI, "MANIFEST_PATH", mp)
    assert CI.main([]) == 1
    assert CI.main(["--fix"]) == 0
    assert "removed: enterprise_ui/assets/style.css" in capsys.readouterr().out


def test_a_failed_extraction_gives_a_short_readable_report(tmp_path):
    root = _project(tmp_path)
    many = {f"pkg/f{i}.py": "x" for i in range(40)}
    man = {"files": {**CI.build_manifest(root, FILES)["files"], **many}}
    nested = root / "veris_ui_update_v9" / "enterprise_ui"
    nested.mkdir(parents=True)
    (nested / "app.py").write_text("x = 1\n")
    out = CI.render(CI.check(root, man), root)
    assert len(out.splitlines()) < 22 and "... and 35 more" in out                 # résumé, pas 40 lignes
    assert out.index("SUB-FOLDER") < out.index("missing:")                          # l'erreur principale d'abord

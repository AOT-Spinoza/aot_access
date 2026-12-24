"""Unit tests for Config — settings-mode and root_dir-mode path resolution."""

from pathlib import Path

import pytest
import yaml

from AOTaccess.config import _RELATIVE_LAYOUT, Config
from AOTaccess.errors import ConfigError


@pytest.fixture
def settings_file(tmp_path):
    path = tmp_path / "settings.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "paths": {"roi": "/data/roi", "glmsingle": "/data/glm"},
                "parameters": {"run_number": 10},
            }
        )
    )
    return path


def test_settings_mode_resolves_path(settings_file):
    cfg = Config(settings_path=settings_file)
    assert cfg.path("roi") == Path("/data/roi")
    assert cfg.path("glmsingle") == Path("/data/glm")


def test_settings_mode_unknown_key_raises(settings_file):
    cfg = Config(settings_path=settings_file)
    with pytest.raises(ConfigError):
        cfg.path("does-not-exist")


def test_param_lookup(settings_file):
    cfg = Config(settings_path=settings_file)
    assert cfg.param("run_number") == 10
    assert cfg.param("absent", default=7) == 7


def test_root_dir_mode_uses_canonical_layout():
    cfg = Config(root_dir="/ds")
    assert cfg.path("roi") == Path("/ds/derivatives/roi")
    assert cfg.path("glmsingle") == Path("/ds/derivatives/glmsingle")
    assert cfg.path("localizers") == Path("/ds/derivatives/localizers")
    assert cfg.path("transforms") == Path("/ds/derivatives/transforms")
    assert cfg.path("freesurfer") == Path("/ds/derivatives/freesurfer_AOT")
    assert cfg.path("pycortex") == Path("/ds/derivatives/pycortex")
    assert cfg.path("anatomy_7t") == Path("/ds/derivatives/anat-7T")
    assert cfg.path("dataset") == Path("/ds")


def test_root_dir_mode_unknown_key_raises():
    cfg = Config(root_dir="/ds")
    with pytest.raises(ConfigError):
        cfg.path("not-a-store")


def test_root_dir_mode_anatomy_stays_under_the_root():
    """A relocated copy must not reach back to the cluster for anatomy."""
    cfg = Config(root_dir="/ds")
    assert cfg.anatomy_root() == Path("/ds/derivatives/anat-3T")


def test_missing_settings_file_raises(tmp_path):
    cfg = Config(settings_path=tmp_path / "nope.yml")
    with pytest.raises(ConfigError):
        _ = cfg.settings


def test_env_var_overrides_settings_path(settings_file, monkeypatch):
    monkeypatch.setenv("AOT_SETTINGS", str(settings_file))
    cfg = Config()
    assert cfg.path("glmsingle") == Path("/data/glm")


def test_anatomy_root_prefers_the_settings(tmp_path):
    anatomy = tmp_path / "anat"
    anatomy.mkdir()
    settings = tmp_path / "settings.yml"
    settings.write_text(yaml.safe_dump({"paths": {"anatomy": str(anatomy)}}))
    assert Config(settings_path=settings).anatomy_root() == anatomy


def test_anatomy_root_does_not_leave_the_settings_for_another_dataset(tmp_path, monkeypatch):
    """A copy whose anatomy is absent must say so, not read that of the cluster."""
    monkeypatch.setattr("AOTaccess.config._ANATOMY_ROOTS", (str(tmp_path),))
    settings = tmp_path / "settings.yml"
    settings.write_text(yaml.safe_dump({"paths": {"anatomy": str(tmp_path / "absent")}}))
    assert Config(settings_path=settings).anatomy_root() == tmp_path / "absent"


def test_anatomy_root_without_a_settings_entry(settings_file, monkeypatch, tmp_path):
    monkeypatch.setattr("AOTaccess.config._ANATOMY_ROOTS", (str(tmp_path / "no"), str(tmp_path)))
    assert Config(settings_path=settings_file).anatomy_root() == tmp_path


def test_packaged_settings_and_root_dir_layout_agree(monkeypatch):
    """Every store has a path in both modes, at the same place in the dataset."""
    monkeypatch.delenv("AOT_SETTINGS", raising=False)
    cfg = Config()
    assert set(cfg.settings["paths"]) == set(_RELATIVE_LAYOUT)
    relocated = Config(root_dir=cfg.path("dataset"))
    for store in _RELATIVE_LAYOUT:
        assert cfg.path(store) == relocated.path(store), store


def test_design_settings_store_is_gone():
    # the design is read from the events files in BIDS
    for cfg in (Config(), Config(root_dir="/ds")):
        with pytest.raises(ConfigError):
            cfg.path("AOTdesignsettings")

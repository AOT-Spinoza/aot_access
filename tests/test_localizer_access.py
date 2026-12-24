"""Tests for LocalizerAccess — manifest discovery, resolution and reads."""

import shutil

import numpy as np
import pytest

from AOTaccess.localizer_access import LocalizerAccess
from AOTaccess.errors import DataNotFoundError


def test_discovery_from_synthetic_manifest(synthetic_localizers):
    la = LocalizerAccess(root_dir=synthetic_localizers)
    assert la.localizers() == ["demo"]
    assert la.kind("demo") == "parametric"
    assert la.subjects("demo") == ["sub-001"]
    assert "alpha" in la.maps("demo")
    assert la.maps("demo", model="m1") == ["alpha", "beta"]


def test_read_map_uses_manifest_defaults(synthetic_localizers):
    la = LocalizerAccess(root_dir=synthetic_localizers)
    arr = la.read_map("demo", 1, "alpha")
    assert arr.shape == (3, 3, 3)


def test_map_path_for_model_independent_map(synthetic_localizers):
    la = LocalizerAccess(root_dir=synthetic_localizers)
    path = la.map_path("demo", "sub-001", "beta")
    assert path.name == "sub-001_model-m1_res-2p0mm_beta.nii.gz"
    assert la.map_path("demo", np.int64(1), "beta") == path


def test_unknown_map_raises(synthetic_localizers):
    la = LocalizerAccess(root_dir=synthetic_localizers)
    with pytest.raises(ValueError):
        la.read_map("demo", 1, "nope")


def test_unknown_parameters_are_refused(synthetic_localizers):
    """They used to be dropped, which gave the default map."""
    la = LocalizerAccess(root_dir=synthetic_localizers)
    for call in (la.map_path, la.read_map):
        with pytest.raises(ValueError, match=r"\['resolution'\].*\['model', 'res'\]"):
            call("demo", 1, "alpha", resolution="1p25mm")
    assert "res-1p25mm" in la.map_path("demo", 1, "alpha", res="1p25mm").name


def test_missing_manifest_raises_data_not_found(synthetic_localizers):
    la = LocalizerAccess(root_dir=synthetic_localizers)
    with pytest.raises(DataNotFoundError):
        la.manifest("ghost")


def test_missing_file_raises_data_not_found(synthetic_localizers):
    la = LocalizerAccess(root_dir=synthetic_localizers)
    with pytest.raises(DataNotFoundError):
        la.read_map("demo", 2, "alpha")  # sub-002 has no file


def test_copy_of_a_store_is_not_a_localizer(synthetic_localizers):
    """A folder counts only if its manifest names the folder itself."""
    store = synthetic_localizers / "derivatives" / "localizers"
    shutil.copytree(store / "demo", store / "demo_bu")
    la = LocalizerAccess(root_dir=synthetic_localizers)
    assert la.localizers() == ["demo"]
    for call in (la.manifest, la.subjects, la.maps):
        with pytest.raises(DataNotFoundError, match="'demo_bu' is not a localizer.*'demo'"):
            call("demo_bu")
    with pytest.raises(DataNotFoundError, match="not a localizer"):
        la.read_map("demo_bu", 1, "alpha")
    assert la.read_map("demo", 1, "alpha").shape == (3, 3, 3)


def test_localizers_empty_when_store_absent(tmp_path):
    la = LocalizerAccess(root_dir=tmp_path)
    assert la.localizers() == []


@pytest.mark.cluster
def test_real_prf_localizer(aot_config):
    la = LocalizerAccess(config=aot_config)
    assert "prf" in la.localizers()
    assert la.kind("prf") == "parametric"
    assert la.read_map("prf", 6, "noiseceiling").ndim == 3
    # Fit maps exist only once the pipeline repopulates a fits/ dir (during
    # the Aug-2026 migration all fits live in fits_old* renames).
    for sub in (3, 4, 5, 6, 7, 8):
        if la.map_path("prf", sub, "ecc").exists():
            assert la.read_map("prf", sub, "ecc").ndim == 3
            break
    else:
        pytest.skip("no populated fits/ in the pRF store yet (mid-migration)")


@pytest.mark.cluster
def test_real_store_lists_the_three_localizers_only(aot_config):
    la = LocalizerAccess(config=aot_config)
    assert la.localizers() == ["floc", "prf", "time"]
    for localizer in la.localizers():
        assert la.subjects(localizer) == [f"sub-{s:03d}" for s in range(1, 9)]
    with pytest.raises(DataNotFoundError):
        la.manifest("prf_bu")


@pytest.mark.cluster
def test_real_prf_run_part_cv_holds_r2_only(aot_config):
    la = LocalizerAccess(config=aot_config)
    assert la.read_map("prf", 3, "r2", runpart="cv").ndim == 3
    with pytest.raises(DataNotFoundError, match="run-cv_model-gauss.*_ecc.nii.gz"):
        la.read_map("prf", 3, "ecc", runpart="cv")


@pytest.mark.cluster
def test_real_parameters_have_one_name(aot_config):
    la = LocalizerAccess(config=aot_config)
    assert la.read_map("floc", 1, "facesVsOthers", resolution="1p25mm").shape == (110, 130, 138)
    for localizer, name, wrong in (("floc", "facesVsOthers", {"res": "1p25mm"}),
                                   ("floc", "facesVsOthers", {"statistic": "effect"}),
                                   ("prf", "r2", {"run": "cv"})):
        with pytest.raises(ValueError, match="has no parameter"):
            la.read_map(localizer, 1, name, **wrong)


@pytest.mark.cluster
def test_prf_median_timeseries(aot_config):
    """The pRF median/medianpsc summary timeseries read."""
    la = LocalizerAccess(config=aot_config)
    median = la.read_map("prf", 6, "median")              # 4-D timeseries
    medianpsc = la.read_map("prf", 6, "medianpsc")        # 4-D timeseries
    assert median.ndim == 4 and median.shape[:3] == (65, 75, 86)
    assert medianpsc.ndim == 4 and medianpsc.shape[:3] == (65, 75, 86)


def test_example_manifest_declares_no_noisepool():
    """Noise-pool masks are out of scope for the pRF localizer.

    The pRF pipeline emitted some noise-pool masks, but they are not a
    pRF product — noise-pool work is a separate project — so the
    manifest must neither list the map nor carry a template for it.
    """
    import yaml
    from pathlib import Path

    schema = (
        Path(__file__).resolve().parents[1]
        / "schemas/localizer-manifest.example.yaml"
    )
    manifest = yaml.safe_load(schema.read_text())
    assert "noisepool" not in manifest["maps"]
    assert "noisepool" not in manifest["path_templates"]

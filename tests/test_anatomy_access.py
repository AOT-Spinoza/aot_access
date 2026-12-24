"""Tests for AnatomyAccess — FreeSurfer cortex gray-matter masks."""

import numpy as np
import nibabel as nib
import pytest

from AOTaccess.anatomy_access import AnatomyAccess
from AOTaccess.errors import DataNotFoundError


def test_gray_matter_mask_rejects_unknown_variant():
    """Pure unit — variant validation runs before disk."""
    a = AnatomyAccess()
    with pytest.raises(ValueError):
        a.gray_matter_mask_path(1, resolution="2p0mm", variant="nope")


@pytest.mark.cluster
def test_t1w_path_resolves(aot_config):
    a = AnatomyAccess(config=aot_config)
    path = a.t1w_path(1, resolution="2p0mm")
    assert path.exists()
    assert path.name == (
        "sub-001_ses-3Tanat_T1w_FS_T2BM_crop_resampled.nii.gz"
    )


@pytest.mark.cluster
def test_t1w_matches_functional_grid(aot_config):
    """The T1 underlay and GLMsingle maps require no resampling."""
    from AOTaccess.glmsingle_access import GLMSingleAccess

    a = AnatomyAccess(config=aot_config)
    glm = GLMSingleAccess(config=aot_config)
    t1w = a.read_t1w(1, resolution="2p0mm")
    nc_path = glm.get_noiseceiling_path(
        1, 1, resolution="2p0mm", direction="fw"
    )
    nc = nib.load(nc_path)

    assert t1w.shape == nc.shape
    np.testing.assert_allclose(t1w.affine, nc.affine, atol=1e-5)


@pytest.mark.cluster
def test_gray_matter_mask_path_resolves(aot_config):
    a = AnatomyAccess(config=aot_config)
    p = a.gray_matter_mask_path(1, resolution="2p0mm", variant="cortex")
    assert p.exists()
    assert p.name == "sub-001_FScortexGM_T2BM_crop_resampled.nii.gz"


@pytest.mark.cluster
def test_read_cortex_returns_bool(aot_config):
    """Binary variants → bool, by variant convention."""
    a = AnatomyAccess(config=aot_config)
    cortex = a.read_gray_matter_mask(1, resolution="2p0mm", variant="cortex")
    dil = a.read_gray_matter_mask(1, resolution="2p0mm", variant="cortex_dil")
    assert cortex.shape == (69, 81, 86)
    assert cortex.dtype == bool and dil.dtype == bool
    # Dilation strictly grows the mask.
    assert int(dil.sum()) > int(cortex.sum())


@pytest.mark.cluster
def test_read_cortex_sm_returns_float(aot_config):
    """Soft variant → float in [0, 1] (no automatic binarisation)."""
    a = AnatomyAccess(config=aot_config)
    sm = a.read_gray_matter_mask(1, resolution="2p0mm", variant="cortex_sm")
    assert sm.shape == (69, 81, 86)
    assert sm.dtype != bool
    assert 0.0 <= sm.min() and sm.max() <= 1.0
    # Intermediate values are present — confirms softness.
    assert int((sm > 0).sum()) > int((sm == 1).sum())


@pytest.mark.cluster
def test_missing_subject_raises_data_not_found(aot_config):
    a = AnatomyAccess(config=aot_config)
    with pytest.raises(DataNotFoundError):
        a.read_gray_matter_mask(99, resolution="2p0mm", variant="cortex")


# ---------------------------------------------------------------------------
# synthetic (root_dir) coverage for the fiducial T2w target and brain mask
# ---------------------------------------------------------------------------
import numpy as _np
import nibabel as _nib


def _save_nii(path, data=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = _np.zeros((4, 4, 4), dtype=_np.float32) if data is None else _np.asarray(data)
    _nib.save(_nib.Nifti1Image(arr, _np.eye(4)), str(path))


@pytest.fixture
def synthetic_anatomy(tmp_path):
    root = tmp_path / "derivatives" / "anat-3T"
    fid = root / "sub-004" / "fiducial" / "res-1p25mm"
    _save_nii(fid / "sub-004_ses-3Tanat_T2w_brain_T2BM_crop_resampled.nii.gz")
    _save_nii(fid / "sub-004_ses-3Tanat_T2w_brainmask_T2BM_crop_resampled.nii.gz")
    return tmp_path


def test_t2w_fiducial_path(synthetic_anatomy):
    a = AnatomyAccess(root_dir=synthetic_anatomy)
    path = a.t2w_fiducial_path(4, resolution="1p25mm")
    assert path.exists()
    assert path.name == "sub-004_ses-3Tanat_T2w_brain_T2BM_crop_resampled.nii.gz"


def test_fiducial_mask_path_and_reads(synthetic_anatomy):
    a = AnatomyAccess(root_dir=synthetic_anatomy)
    assert a.fiducial_mask_path(4, resolution="1p25mm").exists()
    assert a.read_t2w_fiducial(4, resolution="1p25mm").shape == (4, 4, 4)
    assert a.read_fiducial_mask(4, resolution="1p25mm").shape == (4, 4, 4)


def test_fiducial_readers_missing_raise(synthetic_anatomy):
    a = AnatomyAccess(root_dir=synthetic_anatomy)
    with pytest.raises(DataNotFoundError):
        a.read_t2w_fiducial(4, resolution="2p0mm")
    with pytest.raises(DataNotFoundError):
        a.read_fiducial_mask(4, resolution="2p0mm")


# ---------------------------------------------------------------------------
# 7T quantitative anatomy
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_7t(tmp_path):
    sub = tmp_path / "derivatives" / "anat-7T" / "sub-004"
    stem = "sub-004_ses-AOTanat_acq-"
    _save_nii(sub / "T1" / f"{stem}mp2rageUP_space-3T_T1map.nii.gz", _np.full((4, 4, 4), 2000.0))
    _save_nii(sub / "qsm" / f"{stem}MEGRE_space-3T_desc-veins_mask.nii.gz")
    return tmp_path


def test_anat7t_reads_the_named_map(synthetic_7t):
    a = AnatomyAccess(root_dir=synthetic_7t)
    img = a.read_anat7t(4, "T1map")
    assert float(_np.asarray(img.dataobj).max()) == 2000.0
    assert a.anat7t_path(4, "veins").parent.name == "qsm"
    assert a.available_anat7t(4) == ["T1map", "veins"]


def test_anat7t_missing_file_and_unknown_name(synthetic_7t):
    a = AnatomyAccess(root_dir=synthetic_7t)
    with pytest.raises(DataNotFoundError, match="T2starmap"):
        a.read_anat7t(4, "T2starmap")
    with pytest.raises(ValueError, match="T1map"):
        a.anat7t_path(4, "T1")
    with pytest.raises(DataNotFoundError, match="sub-009"):
        a.available_anat7t(9)


def test_anat7t_units_are_listed_for_the_quantitative_maps():
    maps = AnatomyAccess.anat7t_maps()
    assert {n: maps[n]["unit"] for n in ("T1map", "T2starmap", "Chimap")} == {
        "T1map": "ms", "T2starmap": "ms", "Chimap": "ppm"}
    assert all(set(m) == {"unit", "description"} for m in maps.values())


@pytest.mark.cluster
def test_every_anat7t_file_is_reachable_by_name(aot_config):
    """Names and files match one to one, so nothing in the store is hidden."""
    a = AnatomyAccess(config=aot_config)
    for sub in range(1, 9):
        root = aot_config.path("anatomy_7t") / f"sub-{sub:03d}"
        on_disk = {p for p in root.rglob("*.nii.gz") if not p.name.startswith("._")}
        assert {a.anat7t_path(sub, n) for n in a.available_anat7t(sub)} == on_disk
        missing = set(a.anat7t_maps()) - set(a.available_anat7t(sub))
        assert missing == ({"inplaneT2"} if sub in (1, 5) else set())


@pytest.mark.cluster
@pytest.mark.parametrize("sub", range(1, 9))
def test_anat7t_shares_the_freesurfer_grid(aot_config, sub):
    from AOTaccess.freesurfer_access import FreeSurferAccess

    a = AnatomyAccess(config=aot_config)
    t1 = FreeSurferAccess(config=aot_config).read_t1(sub)
    for name in a.available_anat7t(sub):
        img = a.read_anat7t(sub, name)
        assert img.shape == t1.shape == (512, 512, 512)
        np.testing.assert_allclose(img.affine, t1.affine, atol=1e-3)


@pytest.mark.cluster
def test_anat7t_t1_separates_white_from_gray_matter(aot_config):
    """Units and alignment on real tissue: 7T T1 is ~1.3 s in WM, ~2.2 s in cortex."""
    from AOTaccess.freesurfer_access import FreeSurferAccess

    t1 = np.asarray(AnatomyAccess(config=aot_config).read_anat7t(2, "T1map").dataobj,
                    dtype=np.float32)
    ribbon = np.asarray(FreeSurferAccess(config=aot_config).read_ribbon(2).dataobj)
    assert 1200 < np.median(t1[np.isin(ribbon, (2, 41))]) < 1450
    assert 2000 < np.median(t1[np.isin(ribbon, (3, 42))]) < 2500

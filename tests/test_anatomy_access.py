"""Tests for AnatomyAccess: masks and images at 3T, quantitative maps at 7T.

The resampled 7T maps are tested where they are installed in the dataset. Before
that, set ``AOT_ANAT7T_STAGING`` to a folder that holds their ``sub-*`` folders;
without either, these tests are skipped.
"""

import json
import os
from pathlib import Path
import re

import numpy as np
import nibabel as nib
import pytest
import yaml

from AOTaccess.anatomy_access import AnatomyAccess
from AOTaccess.config import Config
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
RESAMPLED_FOLDERS = ("res-2p0mm", "res-1p25mm", "fsnative")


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
    """Names and 0.5 mm files match one to one, so nothing in the store is hidden."""
    a = AnatomyAccess(config=aot_config)
    for sub in range(1, 9):
        root = aot_config.path("anatomy_7t") / f"sub-{sub:03d}"
        on_disk = {p for p in root.rglob("*.nii.gz")
                   if not p.name.startswith("._") and p.parent.name not in RESAMPLED_FOLDERS}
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


# ---------------------------------------------------------------------------
# 7T maps on the grids of the betas and on the surface: logic
# ---------------------------------------------------------------------------
def _save_depths(path, data):
    """A GIFTI file with one array per depth, like those of the dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [nib.gifti.GiftiDataArray(np.asarray(row, dtype=np.float32), intent="NIFTI_INTENT_NONE")
              for row in data]
    nib.save(nib.gifti.GiftiImage(darrays=arrays), str(path))


@pytest.fixture
def resampled_7t(synthetic_7t):
    """T1 on the 2 mm grid and on both hemispheres; veins on the 2 mm grid and the left one."""
    sub = synthetic_7t / "derivatives" / "anat-7T" / "sub-004"
    volume = np.full((3, 3, 3), 1500.0, dtype=np.float32)
    volume[0] = np.nan
    stem = "sub-004_ses-AOTanat_acq-"
    _save_nii(sub / "res-2p0mm" / f"{stem}mp2rageUP_space-3T_res-2p0mm_T1map.nii.gz", volume)
    _save_nii(sub / "res-2p0mm" / f"{stem}MEGRE_space-3T_res-2p0mm_desc-veinsFraction_probseg.nii.gz",
              np.full((3, 3, 3), 0.25, dtype=np.float32))
    left = np.arange(30.0).reshape(10, 3)
    left[:, 0] = np.nan
    _save_depths(sub / "fsnative" / f"{stem}mp2rageUP_hemi-L_space-fsnative_desc-equivol10_T1map.func.gii", left)
    _save_depths(sub / "fsnative" / f"{stem}mp2rageUP_hemi-R_space-fsnative_desc-equivol10_T1map.func.gii",
                 100 + np.arange(40.0).reshape(10, 4))
    _save_depths(sub / "fsnative" / f"{stem}MEGRE_hemi-L_space-fsnative_desc-equivol10VeinsFraction_probseg.func.gii",
                 np.zeros((10, 3)))
    return synthetic_7t


def test_anat7t_on_a_beta_grid(resampled_7t):
    a = AnatomyAccess(root_dir=resampled_7t)
    t1 = np.asarray(a.read_anat7t(4, "T1map", resolution="2p0mm").dataobj)
    assert t1.shape == (3, 3, 3)
    assert np.isnan(t1[0]).all() and (t1[1:] == 1500).all()        # as stored, NaN included
    assert float(np.asarray(a.read_anat7t(4, "veins", resolution="2p0mm").dataobj).max()) == 0.25
    # without a resolution, and with that of the originals, nothing changes
    assert a.read_anat7t(4, "T1map").shape == (4, 4, 4)
    assert a.anat7t_path(4, "T1map") == a.anat7t_path(4, "T1map", resolution="0p5mm")
    assert a.anat7t_path(4, "T1map").parent.name == "T1"


@pytest.mark.parametrize("name, grid, surface", [
    ("T1map", "acq-mp2rageUP_space-3T_res-1p25mm_T1map",
     "acq-mp2rageUP_hemi-R_space-fsnative_desc-equivol10_T1map"),
    ("FLAIR", "space-3T_res-1p25mm_FLAIR", "hemi-R_space-fsnative_desc-equivol10_FLAIR"),
    ("T2starw_echo-3", "acq-MEGRE_echo-3_part-mag_space-3T_res-1p25mm_T2starw",
     "acq-MEGRE_echo-3_part-mag_hemi-R_space-fsnative_desc-equivol10_T2starw"),
    ("T1w_mprageise", "acq-mp2rageUP_space-3T_res-1p25mm_desc-mprageise_T1w",
     "acq-mp2rageUP_hemi-R_space-fsnative_desc-equivol10Mprageise_T1w"),
    ("angio_vesselness", "acq-TOFMRA_space-3T_res-1p25mm_desc-vesselness_angio",
     "acq-TOFMRA_hemi-R_space-fsnative_desc-equivol10Vesselness_angio"),
    ("arteries", "acq-TOFMRA_space-3T_res-1p25mm_desc-arteriesFraction_probseg",
     "acq-TOFMRA_hemi-R_space-fsnative_desc-equivol10ArteriesFraction_probseg"),
], ids=["plain", "without-acq", "echo", "desc", "vesselness", "mask"])
def test_names_of_the_resampled_7t_files(name, grid, surface):
    a = AnatomyAccess(root_dir="/ds")
    sub = Path("/ds/derivatives/anat-7T/sub-004")
    assert a.anat7t_path(4, name, "1p25mm") == sub / "res-1p25mm" / f"sub-004_ses-AOTanat_{grid}.nii.gz"
    assert a.anat7t_surface_path(4, name, "rh") == sub / "fsnative" / f"sub-004_ses-AOTanat_{surface}.func.gii"


def test_anat7t_on_the_surface(resampled_7t):
    a = AnatomyAccess(root_dir=resampled_7t)
    left = a.read_anat7t_surface(4, "T1map", hemi="L")
    right = a.read_anat7t_surface(4, "T1map", hemi="rh")
    assert (left.shape, right.shape, left.dtype) == ((10, 3), (10, 4), np.float32)
    assert np.isnan(left[:, 0]).all()
    assert left[2, 1] == 7 and right[2, 1] == 109                  # row = depth, column = vertex
    np.testing.assert_array_equal(a.read_anat7t_surface(4, "T1map"), np.concatenate([left, right], axis=1))


def test_anat7t_depths():
    np.testing.assert_allclose(
        AnatomyAccess.anat7t_depths(), [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])


def test_resampled_7t_errors_say_what_is_missing(resampled_7t):
    a = AnatomyAccess(root_dir=resampled_7t)
    with pytest.raises(DataNotFoundError, match="res-1p25mm/sub-004.*T1map"):
        a.read_anat7t(4, "T1map", resolution="1p25mm")
    with pytest.raises(DataNotFoundError, match="hemi-R.*VeinsFraction"):
        a.read_anat7t_surface(4, "veins")                          # only the left one is there
    with pytest.raises(ValueError, match="1p25mm"):
        a.read_anat7t(4, "T1map", resolution="1p6mm")
    with pytest.raises(ValueError, match="hemi"):
        a.read_anat7t_surface(4, "T1map", hemi="both")
    with pytest.raises(ValueError, match="T1map"):
        a.read_anat7t_surface(4, "T1")


# ---------------------------------------------------------------------------
# 7T maps on the grids of the betas and on the surface: the real files
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def resampled_settings(tmp_path_factory):
    """Settings under which the resampled maps are found, installed or staged."""
    config = Config()
    if any(config.path("anatomy_7t").glob("sub-*/res-2p0mm")):
        return config.settings_path
    staging = os.environ.get("AOT_ANAT7T_STAGING")
    if not staging or not any(Path(staging).glob("sub-*/res-2p0mm")):
        pytest.skip("resampled 7T maps are not installed, and AOT_ANAT7T_STAGING does not point to them")
    paths = dict(config.settings["paths"], anatomy_7t=staging)
    path = tmp_path_factory.mktemp("settings") / "settings.yml"
    path.write_text(yaml.safe_dump(dict(config.settings, paths=paths)))
    return path


@pytest.fixture
def resampled(aot_config, resampled_settings):
    return AnatomyAccess(config=Config(settings_path=resampled_settings))


def _names(sub):
    """The 7T images that a subject should have (inplaneT2 was not acquired in two)."""
    return [n for n in AnatomyAccess.anat7t_maps() if not (n == "inplaneT2" and sub in (1, 5))]


@pytest.mark.cluster
@pytest.mark.parametrize("sub", range(1, 9))
def test_every_resampled_7t_file_is_reachable_by_name(resampled, sub):
    """Names and files match one to one, and each file was made from the image of that name."""
    root = resampled.config.path("anatomy_7t")
    files = {}
    for name in _names(sub):
        for res in ("2p0mm", "1p25mm"):
            files[resampled.anat7t_path(sub, name, res)] = name
        for hemi in "LR":
            files[resampled.anat7t_surface_path(sub, name, hemi)] = name
    on_disk = {p for folder in RESAMPLED_FOLDERS for p in (root / f"sub-{sub:03d}" / folder).iterdir()
               if p.name.endswith((".nii.gz", ".gii")) and not p.name.startswith("._")}
    assert set(files) == on_disk
    for path, name in files.items():
        sidecar = json.loads(Path(re.sub(r"\.(nii\.gz|func\.gii)$", ".json", str(path))).read_text())
        original = resampled.anat7t_path(sub, name).relative_to(root)
        assert sidecar["SourceImage"] == f"derivatives/anat-7T/{original}"


@pytest.mark.cluster
@pytest.mark.parametrize("resolution", ["2p0mm", "1p25mm"])
@pytest.mark.parametrize("sub", range(1, 9))
def test_resampled_7t_volumes_are_on_the_grid_of_the_betas(resampled, sub, resolution):
    from AOTaccess.glmsingle_access import GLMSingleAccess

    glm = GLMSingleAccess(config=resampled.config)
    betas = nib.load(glm.get_session_betas_path(sub, 1, resolution=resolution))
    for name in _names(sub):
        img = resampled.read_anat7t(sub, name, resolution=resolution)
        assert img.shape == betas.shape[:3]
        np.testing.assert_allclose(img.affine, betas.affine, atol=1e-4)


@pytest.mark.cluster
@pytest.mark.parametrize("sub", range(1, 9))
def test_7t_surface_maps_have_the_vertices_and_depths_they_claim(resampled, sub):
    from AOTaccess.surface_beta_access import SurfaceBetaAccess

    betas = SurfaceBetaAccess(config=resampled.config)
    for hemi in "LR":
        for name in _names(sub):
            gii = nib.load(resampled.anat7t_surface_path(sub, name, hemi))
            depths = [float(d.meta["EquivolumeFraction"]) for d in gii.darrays]
            np.testing.assert_allclose(depths, resampled.anat7t_depths())
            assert {d.data.shape for d in gii.darrays} == {(betas.n_vertices(sub, hemi),)}


@pytest.mark.cluster
@pytest.mark.parametrize("sub", [1, 4, 6])
def test_resampled_7t_maps_equal_the_files(resampled, sub):
    """What the readers return, next to nibabel on file names written out here."""
    root = resampled.config.path("anatomy_7t") / f"sub-{sub:03d}"
    stem = f"sub-{sub:03d}_ses-AOTanat_acq-"
    for name, volume, surface in (
        ("T1map", "mp2rageUP_space-3T_res-1p25mm_T1map", "mp2rageUP_{}_space-fsnative_desc-equivol10_T1map"),
        ("veins", "MEGRE_space-3T_res-1p25mm_desc-veinsFraction_probseg",
         "MEGRE_{}_space-fsnative_desc-equivol10VeinsFraction_probseg"),
    ):
        expected = nib.load(root / "res-1p25mm" / f"{stem}{volume}.nii.gz").get_fdata()
        got = resampled.read_anat7t(sub, name, resolution="1p25mm").get_fdata()
        np.testing.assert_array_equal(got, expected)
        left, right = (
            np.stack(nib.load(root / "fsnative" / f"{stem}{surface.format(h)}.func.gii").agg_data())
            for h in ("hemi-L", "hemi-R"))
        np.testing.assert_array_equal(resampled.read_anat7t_surface(sub, name, "L"), left)
        np.testing.assert_array_equal(resampled.read_anat7t_surface(sub, name, "R"), right)
        both = resampled.read_anat7t_surface(sub, name)
        np.testing.assert_array_equal(both[:, :left.shape[1]], left)
        np.testing.assert_array_equal(both[:, left.shape[1]:], right)


@pytest.mark.cluster
@pytest.mark.parametrize("sub", [2, 6])
def test_resampled_7t_values(resampled, sub):
    """NaN where there is no data, fractions for the vessels, and T1 of real tissue."""
    cortex = resampled.read_gray_matter_mask(sub, resolution="2p0mm")
    t1 = resampled.read_anat7t(sub, "T1map", resolution="2p0mm").get_fdata()
    assert np.isnan(t1).any() and not (t1 == 0).any()
    assert np.isnan(t1[cortex]).mean() < 0.01
    assert 1900 < np.nanmedian(t1[cortex]) < 2500                  # ms
    for name in ("veins", "arteries"):
        fraction = resampled.read_anat7t(sub, name, resolution="2p0mm").get_fdata()
        inside = fraction[np.isfinite(fraction)]
        assert inside.min() == 0 and inside.max() <= 1
        assert ((inside > 0) & (inside < 1)).any()

    profile = np.nanmedian(resampled.read_anat7t_surface(sub, "T1map"), axis=1)
    assert (np.diff(profile) > 0).all()                            # from white matter to pia
    assert 1500 < profile[0] and profile[-1] < 3200
    medial_wall = np.isnan(resampled.read_anat7t_surface(sub, "T1map")).all(axis=0)
    assert 0.03 < medial_wall.mean() < 0.1


@pytest.mark.cluster
@pytest.mark.parametrize("sub", [2, 6])
def test_resampled_7t_volume_shows_the_same_place(aot_config, resampled, sub):
    """2 mm voxels hold the mean of the 0.5 mm image at the same world coordinates."""
    original = AnatomyAccess(config=aot_config).read_anat7t(sub, "T1map")
    source = np.asarray(original.dataobj, dtype=np.float32)
    img = resampled.read_anat7t(sub, "T1map", resolution="2p0mm")
    ijk = np.argwhere(resampled.read_gray_matter_mask(sub, resolution="2p0mm"))[::50]
    # The edges of a 2 mm voxel cut 0.5 mm voxels in half: 8 points along each axis
    # (two per 0.5 mm) weigh every source voxel by the part that lies inside.
    steps = (np.arange(8) + 0.5) / 8 - 0.5
    points = np.stack(np.meshgrid(steps, steps, steps), axis=-1).reshape(-1, 3)
    xyz = nib.affines.apply_affine(img.affine, ijk[:, None] + points)
    index = np.rint(nib.affines.apply_affine(np.linalg.inv(original.affine), xyz)).astype(int)
    samples = source[tuple(np.moveaxis(index, -1, 0))]
    filled = (samples > 0).all(axis=1)
    values = img.get_fdata()[tuple(ijk.T)]
    assert filled.sum() > 500
    np.testing.assert_allclose(values[filled], samples[filled].mean(axis=1), atol=0.01)


@pytest.mark.cluster
def test_the_guides_example_with_betas(resampled, resampled_settings, monkeypatch):
    """The example of docs/user_guide/anatomy_7t.md runs as printed, and its columns match."""
    guide = Path(__file__).resolve().parents[1] / "docs/user_guide/anatomy_7t.md"
    code, = [b for b in re.findall(r"```python\n(.*?)```", guide.read_text(), re.S) if "get_betas" in b]
    monkeypatch.setenv("AOT_SETTINGS", str(resampled_settings))
    printed = {}
    exec(code, printed)
    assert printed["t1_voxels"].shape == (printed["betas"].shape[1],)
    assert printed["t1_depths"].shape == (10, printed["surface_betas"].shape[1])
    assert np.isfinite(printed["t1_voxels"]).mean() > 0.98

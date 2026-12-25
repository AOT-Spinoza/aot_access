"""AOTSubject's betas in T1w, fsnative and fsLR: one interface, one meaning.

The synthetic half builds a small dataset with two full sessions of 720 trials
in all three spaces; the cluster half compares with the real files as nibabel
reads them.
"""

import hashlib
import json
from functools import partial

import nibabel as nib
import numpy as np
import pytest
import yaml
from nibabel.cifti2 import BrainModelAxis, LabelAxis, ScalarAxis

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError, EmptyROIError
from AOTaccess.group import AOTGroup
from AOTaccess.subject import AOTSubject

FSNATIVE = "glmsingle/surface/fsnative_res-1p25mm_projfrac-avg-0-1-0p1_trilinear_v1"
SPACES = ("T1w", "fsnative", "fsLR")
GRID = (3, 3, 2)
N_VERTICES = {"L": 5, "R": 4}


def _axis():
    """Nine locations on the real 59k mesh plus two pairs of voxels."""
    def voxels(name, ijk):
        return BrainModelAxis(name=name, voxel=np.array(ijk), affine=np.eye(4), volume_shape=(4, 4, 4))

    return (
        BrainModelAxis.from_surface([1, 5, 9, 40000], 59292, name="CortexLeft")
        + BrainModelAxis.from_surface([0, 5, 6], 59292, name="CortexRight")
        + voxels("BRAIN_STEM", [[0, 0, 0], [0, 0, 1]])
        + voxels("THALAMUS_LEFT", [[1, 0, 0], [1, 0, 1]])
        + voxels("THALAMUS_RIGHT", [[2, 0, 0], [2, 0, 1]])
    )


def _movies():
    """Per session, the 720 movies: 680 seen once in each session, 40 twice in one.

    In the real design both viewings always share a session; the mixture here
    makes sure that the lookup does not depend on it.
    """
    items = [(v, d) for v in range(1, 361) for d in ("fw", "rv")]
    return {1: items[:700] + items[:20], 2: items[700:] + items[20:700][::-1] + items[700:]}


def _save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


def _write_betas(d, ses, betas):
    """``betas``: per space (720, n) raw values."""
    affine = np.eye(4)
    vol = np.full(GRID + (720,), np.nan, dtype=np.float32)
    vol[np.ones(GRID, bool)] = betas["T1w"].T
    folder = d / f"glmsingle/per_session/sub-001/ses-{ses:02d}/space-T1w_res-2p0mm"
    stem = f"sub-001_ses-{ses:02d}_space-T1w_res-2p0mm_model-TYPED_desc-"
    _save(nib.Nifti1Image(vol, affine), folder / f"{stem}betasmd.nii.gz")
    z = (vol - vol.mean(-1, keepdims=True)) / vol.std(-1, keepdims=True)
    _save(nib.Nifti1Image(z, affine), folder / f"{stem}betasmdzscore.nii.gz")

    folder = d / FSNATIVE / f"sub-001/ses-{ses:02d}"
    left, right = np.split(betas["fsnative"], [N_VERTICES["L"]], axis=1)
    for name, part in (("lh", left), ("rh", right)):
        _save(nib.MGHImage(part.T[:, None, None, :], affine), folder / f"{name}.betas.mgh")
    (folder / "trials.tsv").write_text("frame_index_zero_based\trun\tmovie_file\n")
    (folder / "manifest.json").write_text(json.dumps({
        "identity": {"subject": "sub-001", "session": f"ses-{ses:02d}"},
        "outputs": {
            p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size_bytes": p.stat().st_size}
            for p in sorted(folder.iterdir())
        },
    }))

    path = d / f"glmsingle/cifti/sub-001/ses-{ses:02d}/func" / (
        f"sub-001_ses-{ses:02d}_task-AOT_space-fsLR_den-170k_desc-betas_bold.dscalar.nii"
    )
    _save(nib.Cifti2Image(betas["fsLR"], (ScalarAxis([str(i) for i in range(720)]), _axis())), path)
    return z


def _write_events(root, ses, movies):
    """Ten runs of 84 movies, the first and every seventh of them blank."""
    movies = iter(movies)
    func = root / f"bids/aot/sub-001/ses-{ses:02d}/func"
    prep = root / f"derivatives/aot_prep/sub-001/ses-{ses:02d}/func"
    func.mkdir(parents=True)
    prep.mkdir(parents=True)
    for run in range(1, 11):
        rows = ["trial_nr\tonset\tevent_type\tmovie_file"]
        for i in range(84):
            name = "blank" if i % 7 == 0 else "stim/{:04d}_{}.mp4".format(*next(movies))
            rows += [f"{i + 2}\t{i}\tfix_pre\t", f"{i + 2}\t{i}.5\tmovie\t{name}"]
        stem = f"sub-001_ses-{ses:02d}_task-AOT_run-{run:02d}"
        (func / f"{stem}_events.tsv").write_text("\n".join(rows) + "\n")
        (func / f"{stem}_expsettings.yml").touch()
        (prep / f"sub-001_ses-{ses:02d}_run-{run:02d}_bold.nii.gz").touch()


def _write_rois(d):
    """'demo' and a hand-drawn atlas, both with an ROI called A.

    In demo A lies in both hemispheres and B-left in the left only. E is empty
    everywhere, and A is empty in the left hemisphere of the volume at 1p25mm.
    """
    vertices = {
        ("demo", "A", "L"): [1, 2], ("demo", "A", "R"): [0], ("demo", "B_left", "L"): [2, 3],
        ("demo", "E", "L"): [], ("demo", "E", "R"): [],
        ("manual_retinotopy", "A", "L"): [4], ("manual_retinotopy", "A", "R"): [3],
    }
    voxels = {("demo", "A"): [0, 4], ("demo", "B_left"): [5], ("demo", "E"): [],
              ("manual_retinotopy", "A"): [7, 9]}
    sub = d / "roi/sub-001"
    for (atlas, roi, hemi), at in vertices.items():
        label = np.zeros(N_VERTICES[hemi], dtype=np.int32)
        label[at] = 1
        array = nib.gifti.GiftiDataArray(label, intent="NIFTI_INTENT_LABEL", datatype="NIFTI_TYPE_INT32")
        _save(nib.gifti.GiftiImage(darrays=[array]), sub / f"fsnative/{atlas}_{hemi}_{roi}.label.gii")
    for (atlas, roi), at in voxels.items():
        mask = np.isin(np.arange(np.prod(GRID)), at).reshape(GRID).astype(np.uint8)
        _save(
            nib.Nifti1Image(mask, np.eye(4)),
            sub / f"fsnative_volume/atlas-{atlas}/res-2p0mm/cons-balanced/{roi}.nii.gz",
        )
    for (roi, hemi), at in {("A", "L"): 4, ("A", "R"): 6, ("B_left", "L"): 5,
                            ("E", "L"): [], ("E", "R"): []}.items():
        mask = np.isin(np.arange(np.prod(GRID)), at).reshape(GRID).astype(np.uint8)
        _save(nib.Nifti1Image(mask, np.eye(4)), sub / f"fsnative_volume/demo_{hemi}_{roi}.nii.gz")
    # The label files keep the medial wall and leave subcortex out. Those of the
    # group differ from the subject's own, which exist for demo only.
    for name, left, right in (
        ("sub-001/demo", {5: 1, 9: 1, 40000: 2, 7: 2}, {5: 1}),
        ("group/demo", {1: 1}, {0: 1}),
        ("group/manual_retinotopy", {1: 1}, {6: 1}),
    ):
        axis = BrainModelAxis.from_surface(np.arange(59292), 59292, name="CortexLeft")
        axis = axis + BrainModelAxis.from_surface(np.arange(59292), 59292, name="CortexRight")
        keys = np.zeros((1, 2 * 59292), dtype=np.float32)
        for vertex, key in left.items():
            keys[0, vertex] = key
        for vertex, key in right.items():
            keys[0, 59292 + vertex] = key
        table = {0: ("???", (0, 0, 0, 0)), 1: ("A", (1, 0, 0, 1)), 2: ("B-left", (0, 1, 0, 1))}
        _save(nib.Cifti2Image(keys, (LabelAxis(["atlas"], [table]), axis)), d / f"roi/{name}.dlabel.nii")
    manifest = {
        "atlases": {
            "demo": {"rois": ["A", "B_left", "E"], "rois_by_hemi": {"L": ["A", "B_left", "E"], "R": ["A", "E"]}},
            "manual_retinotopy": {"rois": ["A"], "rois_by_hemi": {"L": ["A"], "R": ["A"]}},
        },
        "rois": {"A": {}, "B_left": {}, "E": {}},
        "subjects": {"sub-001": {
            "rois": ["A", "B_left", "E"],
            "missing_rois": {"E": "demo: the atlas lists E but does not use it", "A": "demo: empty at 1.25 mm"},
            "empty_outputs": [
                {"atlas": "demo", "roi": "E", "hemi": h, "template": "fsnative_surface_label"} for h in "LR"
            ] + [{"atlas": "demo", "roi": "A", "hemi": "L", "res": "1p25mm", "cons": ["balanced"],
                  "template": "fsnative_volume_mask_per_hemi"}],
            "absent_outputs": [], "absent_atlases": [],
        }},
        "resolutions": {"fsnative": ["2p0mm"]},
        "path_templates": {
            "fsnative_surface_label": {
                "template": "sub-{sub}/fsnative/{atlas}_{hemi}_{roi}.label.gii",
                "parameters": ["sub", "atlas", "hemi", "roi"],
            },
            "fsnative_volume_mask_bilateral": {
                "template": "sub-{sub}/fsnative_volume/atlas-{atlas}/res-{res}/cons-{cons}/{roi}.nii.gz",
                "parameters": ["sub", "atlas", "roi", "res", "cons"],
            },
            "fsnative_volume_mask_per_hemi": {
                "template": "sub-{sub}/fsnative_volume/{atlas}_{hemi}_{roi}.nii.gz",
                "parameters": ["sub", "atlas", "roi", "hemi", "res", "cons"],
            },
            "cifti_170k_dlabel": {"template": "group/{atlas}.dlabel.nii", "parameters": ["atlas"]},
            "cifti_170k_dlabel_per_subject": {
                "template": "sub-{sub}/{atlas}.dlabel.nii", "parameters": ["sub", "atlas"], "atlases": ["demo"],
            },
        },
    }
    (d / "roi/MANIFEST.yaml").write_text(yaml.safe_dump(manifest))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """(root, raw betas per session and space, movies per session)."""
    root = tmp_path_factory.mktemp("dataset")
    d = root / "derivatives"
    rng = np.random.default_rng(1)
    sizes = {"T1w": int(np.prod(GRID)), "fsnative": sum(N_VERTICES.values()), "fsLR": len(_axis())}
    raw, zvol, movies = {}, {}, _movies()
    for ses in (1, 2):
        raw[ses] = {s: rng.normal(ses, 3, size=(720, n)).astype(np.float32) for s, n in sizes.items()}
        raw[ses]["fsnative"][:, 3] = np.nan
        raw[ses]["fsLR"][:, 2] = np.nan
        raw[ses]["fsLR"][5, 1] = 0
        zvol[ses] = _write_betas(d, ses, raw[ses])
        _write_events(root, ses, movies[ses])
    seen = {}
    for ses in (1, 2):
        for i, movie in enumerate(movies[ses]):
            seen.setdefault(movie, []).append(zvol[ses][..., i])
    for (video, direction), both in seen.items():
        if video in (1, 2, 200, 360):
            _save(
                nib.Nifti1Image(np.stack(both), np.eye(4)),
                d / f"glmsingle/per_video/sub-001/space-T1w_res-2p0mm/{direction}"
                f"/sub-001_space-T1w_res-2p0mm_model-TYPED_desc-{video:04d}betaszscore.nii.gz",
            )
    cortex = d / "anat-3T/sub-001/fiducial/res-2p0mm/sub-001_FScortexGM_dil_T2BM_crop_resampled.nii.gz"
    gray = np.ones(GRID, dtype=np.uint8)
    gray.flat[0] = 0
    _save(nib.Nifti1Image(gray, np.eye(4)), cortex)
    _save(
        nib.Nifti1Image(gray, np.eye(4)),
        cortex.parent / "sub-001_ses-3Tanat_T1w_FS_T2BM_crop_resampled.nii.gz",
    )
    _write_rois(d)
    # Voxel 0 is outside the brain mask, so T1w results lack it.
    for ses in raw:
        raw[ses]["T1w"] = raw[ses]["T1w"][:, 1:]
    return root, raw, movies


@pytest.fixture
def sub(dataset):
    return AOTSubject(1, config=Config(root_dir=dataset[0]))


def _z(betas):
    betas = betas.astype(float)
    return (betas - betas.mean(axis=0)) / betas.std(axis=0)


# ----- values ---------------------------------------------------------------


@pytest.mark.parametrize("space", SPACES)
def test_session_betas_raw_and_zscored(sub, dataset, space):
    raw = dataset[1][2][space]
    np.testing.assert_array_equal(sub.get_betas(2, space=space), raw)
    z = sub.get_betas(2, space=space, zscore=True)
    np.testing.assert_allclose(z, _z(raw), atol=2e-5)
    has_data = ~np.isnan(raw[0])
    np.testing.assert_array_equal(np.isnan(z).any(axis=0), ~has_data)
    np.testing.assert_allclose(z[:, has_data].mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(z[:, has_data].std(axis=0), 1, atol=1e-5)


@pytest.mark.parametrize("space", SPACES)
@pytest.mark.parametrize("video, direction, seen_in", [
    (1, "rv", (1, 1)), (360, "fw", (2, 2)), (200, "fw", (1, 2)), (200, "rv", (1, 2)),
])
def test_video_betas_are_the_two_viewings_in_order(sub, dataset, space, video, direction, seen_in):
    _, raw, movies = dataset
    at = [(ses, i) for ses in (1, 2) for i, m in enumerate(movies[ses]) if m == (video, direction)]
    assert tuple(ses for ses, _ in at) == seen_in
    expected = np.stack([raw[ses][space][i] for ses, i in at])
    np.testing.assert_array_equal(
        sub.get_video_betas(video, direction, space=space, zscore=False), expected
    )
    z = np.stack([_z(raw[ses][space])[i] for ses, i in at])
    np.testing.assert_allclose(sub.get_video_betas(video, direction, space=space), z, atol=2e-5)
    np.testing.assert_allclose(
        sub.get_video_betas(video, direction, space=space, average_repeats=True, zscore=False),
        expected.mean(axis=0), rtol=1e-5,
    )


@pytest.mark.parametrize("space", SPACES)
def test_run_betas_are_the_rows_of_beta_index(sub, dataset, space):
    raw = dataset[1][2][space]
    np.testing.assert_array_equal(sub.get_run_betas(2, 3, space=space, zscore=False), raw[144:216])
    if space != "T1w":  # needs a per-video file for every movie of the run
        np.testing.assert_allclose(sub.get_run_betas(2, 3, space=space), _z(raw)[144:216], atol=2e-5)


def test_zscore_of_a_part_equals_the_part_of_the_zscore(sub, dataset):
    """The remembered mean and SD must land on the right locations."""
    z = _z(dataset[1][1]["fsLR"])
    for kwargs in (dict(structure="THALAMUS_LEFT"), dict(hemi="R"), {}, dict(structure="cortex")):
        where = sub.grayordinates().select(**kwargs)
        np.testing.assert_allclose(
            sub.get_betas(1, space="fsLR", zscore=True, **kwargs), z[:, where], atol=2e-5
        )


# ----- selecting ------------------------------------------------------------


def test_fsnative_selection(sub, dataset):
    raw = dataset[1][1]["fsnative"]
    for left, right in (("L", "R"), ("lh", "rh")):
        np.testing.assert_array_equal(sub.get_betas(1, space="fsnative", hemi=left), raw[:, :5])
        np.testing.assert_array_equal(sub.get_betas(1, space="fsnative", hemi=right), raw[:, 5:])

    def pick(**kwargs):
        return sub.get_betas(1, space="fsnative", atlas="demo", **kwargs)

    np.testing.assert_array_equal(pick(roi="A"), raw[:, [1, 2, 5]])
    np.testing.assert_array_equal(pick(roi="A", hemi="R"), raw[:, [5]])
    np.testing.assert_array_equal(pick(roi="B_left"), raw[:, [2, 3]])
    np.testing.assert_array_equal(pick(roi=["A", "B_left"]), raw[:, [1, 2, 3, 5]])
    np.testing.assert_array_equal(pick(roi="all", hemi="R"), raw[:, [5]])
    np.testing.assert_array_equal(
        pick(mask=[False, True, False, True], hemi="R"), raw[:, [6, 8]]
    )
    with pytest.raises(ValueError, match="Nothing selected"):
        pick(roi="B_left", hemi="R")
    with pytest.raises(DataNotFoundError, match="demo_L_C.label.gii"):
        pick(roi="C")


def test_fslr_selection(sub, dataset):
    raw = dataset[1][1]["fsLR"]

    def pick(**kwargs):
        return sub.get_betas(1, space="fsLR", atlas="demo", **kwargs)

    np.testing.assert_array_equal(pick(hemi="L"), raw[:, [0, 1, 2, 3, 9, 10]])
    np.testing.assert_array_equal(pick(structure="cortex", hemi="R"), raw[:, 4:7])
    np.testing.assert_array_equal(pick(structure=["BRAIN_STEM", "THALAMUS_RIGHT"]), raw[:, [7, 8, 11, 12]])
    np.testing.assert_array_equal(pick(roi="A"), raw[:, [1, 2, 5]])
    np.testing.assert_array_equal(pick(roi="A", hemi="R"), raw[:, [5]])
    np.testing.assert_array_equal(pick(roi=["A", "B_left"]), raw[:, [1, 2, 3, 5]])
    np.testing.assert_array_equal(pick(structure="cortex", hemi="R", mask=[True, False, True]), raw[:, [4, 6]])
    with pytest.raises(DataNotFoundError, match="'C'"):
        pick(roi="C")


@pytest.mark.parametrize("space, demo, drawn", [
    ("T1w", [0 - 1, 4 - 1], [7 - 1, 9 - 1]), ("fsnative", [1, 2, 5], [4, 8]), ("fsLR", [1, 2, 5], [0, 6]),
])
def test_atlas_reaches_the_lookup(sub, dataset, space, demo, drawn):
    """Two atlases may use the same ROI name; a new atlas needs only the manifest."""
    raw = dataset[1][2][space]
    demo = [i for i in demo if i >= 0]                         # voxel 0 is not in the brain mask
    for atlas, at in (("demo", demo), ("manual_retinotopy", drawn)):
        kwargs = dict(roi="A", atlas=atlas, space=space)
        np.testing.assert_array_equal(sub.get_betas(2, **kwargs), raw[:, at])
        np.testing.assert_array_equal(sub.get_run_betas(2, 1, zscore=False, **kwargs), raw[:72][:, at])
        assert sub.get_video_betas(200, **kwargs).shape == (2, len(at))


@pytest.mark.parametrize("space", SPACES)
def test_an_empty_roi_is_an_error_not_an_empty_selection(sub, dataset, space):
    """Its files exist, and "all" passes over it."""
    kwargs = dict(space=space, atlas="demo")
    with pytest.raises(EmptyROIError, match="of E .*\nE: demo: the atlas lists E"):
        sub.get_betas(1, roi="E", **kwargs)
    everything = sub.get_betas(1, roi=["A", "B_left"], **kwargs)
    np.testing.assert_array_equal(sub.get_betas(1, roi="all", **kwargs), everything)
    with pytest.warns(UserWarning, match="Left out: .*of E "):
        np.testing.assert_array_equal(sub.get_betas(1, roi=["A", "B_left", "E"], **kwargs), everything)


def test_fslr_rois_are_the_subjects_own(sub):
    """The group's labels are used only where the subject has none."""
    space = sub.grayordinates()

    def at(sub, atlas="demo"):
        return np.flatnonzero(roi.read_cifti_mask(["A"], space, atlas, sub)).tolist()

    roi = sub.roi
    assert at(1) == [1, 2, 5] and at(None) == [0, 4]
    assert at(1, "manual_retinotopy") == at(None, "manual_retinotopy") == [0, 6]
    assert roi.cifti_dlabel_path("demo", sub=1) == roi.roi_dir / "sub-001/demo.dlabel.nii"
    assert roi.cifti_dlabel_path("demo", den="170k") == roi.roi_dir / "group/demo.dlabel.nii"
    del roi.manifest["path_templates"]["cifti_170k_dlabel_per_subject"]      # an older library
    assert at(1) == [0, 4]


def test_an_atlas_without_surface_labels(sub):
    """As FreeSurfer's aseg: the message says what to do instead."""
    templates = sub.roi.manifest["path_templates"]
    templates["cifti_170k_dlabel"]["atlases"] = ["demo"]
    templates["fsnative_surface_label"]["atlases"] = ["demo"]
    with pytest.raises(ValueError, match="no labels in fsLR.*structure="):
        sub.get_betas(1, space="fsLR", roi="A", atlas="manual_retinotopy")
    with pytest.raises(ValueError, match="no 'fsnative_surface_label' files; atlases that do: ..demo"):
        sub.get_betas(1, space="fsnative", roi="A", atlas="manual_retinotopy")


def test_arguments_that_make_no_sense_are_refused(sub):
    for kwargs, message in (
        (dict(space="fsaverage"), "Unknown space"),
        (dict(hemi="L"), "hemi needs"),
        (dict(structure="cortex"), "structure needs"),
        (dict(space="fsnative", structure="cortex"), "structure needs"),
        (dict(space="fsnative", hemi="both"), "hemi must be"),
        (dict(space="fsLR", structure="HIPPO"), "Unknown structure"),
        (dict(space="fsLR", roi="A", mask=np.ones(13, bool), atlas="demo"), "not both"),
        (dict(space="fsLR", mask=np.ones(12, bool)), "mask shape"),
        (dict(space="fsnative", hemi="L", mask=np.ones(9, bool)), "mask shape"),
        (dict(space="fsnative", mask=np.zeros(9, bool)), "Nothing selected"),
        (dict(mask=np.zeros(17, bool)), "Nothing selected"),
        (dict(mask=np.full(GRID, np.nan)), "contains NaN"),
        (dict(space="fsnative", mask=np.full(9, np.nan)), "contains NaN"),
        (dict(space="fsLR", mask=np.full(13, np.nan)), "contains NaN"),
    ):
        for call in (
            lambda **k: sub.get_betas(1, **k),
            lambda **k: sub.get_video_betas(1, **k),
            lambda **k: sub.get_run_betas(1, 1, **k),
        ):
            with pytest.raises(ValueError, match=message):
                call(**kwargs)
    for space in ("fsnative", "fsLR"):
        with pytest.raises(ValueError, match="nc_threshold"):
            sub.get_betas(1, space=space, nc_threshold=0.1)


def test_a_map_written_by_to_cifti_is_not_a_mask(sub):
    """Its NaN outside the selection would count as selected."""
    kwargs = dict(structure="THALAMUS_LEFT")
    saved = sub.to_cifti(np.ones(2), **kwargs).get_fdata()[0]
    with pytest.raises(ValueError, match="contains NaN"):
        sub.grayordinates().to_cifti(np.ones(13), mask=saved)
    raw = sub.get_betas(1, space="fsLR", **kwargs)
    np.testing.assert_array_equal(sub.get_betas(1, space="fsLR", mask=saved > 0), raw)


def test_an_roi_outside_the_brain_mask_is_not_silently_lost(sub):
    """The default mask is cortex, so it cuts away subcortical ROIs."""
    sub._brain_mask = np.zeros(GRID, dtype=bool)
    sub._brain_mask.flat[[5, 6]] = True
    with pytest.warns(UserWarning, match="Only 1 of the 3 voxels.*default_mask='ncsnr'"):
        assert sub.get_roi_mask(["A", "B_left"], atlas="demo").sum() == 1
    for read in (sub.get_roi_mask, partial(sub.get_betas, 1)):
        with pytest.raises(ValueError, match="Nothing selected.*'ncsnr'"):
            read("A", atlas="demo")


def test_roi_mask_of_one_hemisphere(sub):
    """B_left has no file on the right, which is no error as long as it has one on the left."""
    def voxels(*args):
        return np.flatnonzero(sub.get_roi_mask(args[0], atlas="demo", hemi=args[1])).tolist()

    assert voxels("A", "lh") == voxels("A", "L") == [4]
    assert voxels("all", "L") == [4, 5]
    assert voxels("all", "R") == [6]
    for roi in ("B_left", "C"):
        with pytest.raises(DataNotFoundError, match=roi):
            sub.get_roi_mask(roi, atlas="demo", hemi="R")


def test_other_glm_types_have_no_surface_betas(dataset):
    sub = AOTSubject(1, config=Config(root_dir=dataset[0]), glmtype="TYPEB_FITHRF")
    with pytest.raises(ValueError, match="TYPED"):
        sub.get_betas(1, space="fsLR")


def test_video_or_run_that_was_not_shown(sub):
    with pytest.raises(DataNotFoundError, match="video=999"):
        sub.get_video_betas(999, space="fsLR")
    with pytest.raises(DataNotFoundError, match="run=11"):
        sub.get_run_betas(1, 11, space="fsLR")


def test_trial_info_of_what_does_not_exist(sub):
    for wrong, there in (({"ses": 99}, r"'ses': \[1, 2\]"), ({"ses": "fLocDur"}, r"'ses': \[1, 2\]"),
                         ({"ses": 1, "run": 11}, r"'run': \[1, 2, .*10\]"), ({"run": 11}, "'run'")):
        with pytest.raises(DataNotFoundError, match=there):
            sub.trial_info(**wrong)


def test_labels_and_numbers_from_a_table_name_the_same_trials(sub, dataset):
    raw = dataset[1][2]["fsLR"][144:216]
    for ses, run in (("ses-02", "run-03"), ("02", "03"), ("2", "3"), (np.float64(2), np.int64(3))):
        np.testing.assert_array_equal(
            sub.get_run_betas(ses, run, space="fsLR", zscore=False), raw)
    # the video column has gaps and therefore holds floats
    video = sub.trial_table().video.iloc[1]
    assert video == 1 and isinstance(video, float)
    for space in SPACES:
        np.testing.assert_array_equal(
            sub.get_video_betas(video, space=space), sub.get_video_betas(1, space=space))
    same = AOTSubject(np.int64(1), config=sub.config)
    assert same.sessions() == [1, 2] and len(same.trial_table()) == 2 * 840


# ----- trial table ----------------------------------------------------------


def test_trial_table_numbers(sub, dataset):
    t = sub.trial_table()
    assert list(t.columns) == [
        "ses", "run", "trial", "video", "direction", "rep", "is_blank", "trial_nr", "beta_index",
    ]
    assert (t.trial_nr == t.trial + 2).all()                  # what events.tsv says, blanks included
    assert t[t.is_blank].beta_index.isna().all()
    for ses in (1, 2):
        shown = t[(t.ses == ses) & ~t.is_blank]
        assert shown.beta_index.tolist() == list(range(720))
        assert list(zip(shown.video.astype(int), shown.direction)) == dataset[2][ses]


@pytest.mark.parametrize("remove", ["", "per_session/*/ses-02/*/*.gz", "per_session/*/ses-02/*/*.gz surface"])
def test_trial_table_refuses_events_that_do_not_fit_the_betas(dataset, tmp_path, remove):
    """A run that is absent would shift beta_index; any space's file reveals it."""
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(dataset[0], root)
    for pattern in remove.split():
        for path in list((root / "derivatives/glmsingle").glob(pattern)):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    next((root / "derivatives/aot_prep/sub-001/ses-02/func").glob("*run-04*")).unlink()
    with pytest.raises(ValueError, match="ses=2.*648 non-blank movies.*720 trials"):
        AOTSubject(1, config=Config(root_dir=root)).trial_table()


def test_trial_table_may_be_edited(sub, dataset):
    sub.trial_table().sort_values("video", inplace=True)
    np.testing.assert_array_equal(
        sub.get_run_betas(2, 3, space="fsLR", zscore=False), dataset[1][2]["fsLR"][144:216])


@pytest.mark.parametrize("store, space", [("surface", "fsnative"), ("cifti", "fsLR")])
def test_a_copy_with_the_betas_of_one_space(dataset, tmp_path, store, space):
    """Those betas and BIDS are all that is needed; the volumes are not."""
    glmsingle = tmp_path / "derivatives/glmsingle"
    glmsingle.mkdir(parents=True)
    (glmsingle / store).symlink_to(dataset[0] / "derivatives/glmsingle" / store)
    (tmp_path / "bids").symlink_to(dataset[0] / "bids")
    sub = AOTSubject(1, config=Config(root_dir=tmp_path))
    assert len(sub.trial_table()) == 2 * 840
    raw = dataset[1][2][space]
    np.testing.assert_array_equal(sub.get_run_betas(2, 3, space=space, zscore=False), raw[144:216])
    assert sub.get_video_betas(360, space=space).shape == (2, raw.shape[1])


def test_a_subject_without_data_is_an_error(dataset):
    with pytest.raises(DataNotFoundError, match="sub=9.*glmsingle"):
        AOTSubject(9, config=Config(root_dir=dataset[0])).trial_table()


def test_trial_table_works_without_any_betas(dataset, tmp_path):
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(dataset[0], root, ignore=shutil.ignore_patterns("*.nii", "*.nii.gz", "*.mgh"))
    for path in (dataset[0] / "derivatives/aot_prep").rglob("*.nii.gz"):
        (root / path.relative_to(dataset[0])).touch()
    assert len(AOTSubject(1, config=Config(root_dir=root)).trial_table()) == 2 * 840


# ----- writing --------------------------------------------------------------


def test_to_cifti_puts_a_selection_back(sub, dataset, tmp_path):
    path = tmp_path / "x.dscalar.nii"
    for kwargs, at in (
        ({}, list(range(13))),
        (dict(structure="THALAMUS_LEFT"), [9, 10]),
        (dict(roi="A", atlas="manual_retinotopy"), [0, 6]),
        (dict(hemi="R", structure="cortex", mask=[True, False, True]), [4, 6]),
    ):
        values = sub.get_betas(1, space="fsLR", **kwargs)[:2]
        sub.to_cifti(values, path, names=["a", "b"], **kwargs)
        img = nib.load(path)
        expected = np.full((2, 13), np.nan)
        expected[:, at] = dataset[1][1]["fsLR"][:2][:, at]
        np.testing.assert_array_equal(img.get_fdata(), expected)
        assert img.header.get_axis(1) == _axis()
        assert list(img.header.get_axis(0).name) == ["a", "b"]


def test_to_gifti_fsnative(sub, dataset, tmp_path):
    raw = dataset[1][1]["fsnative"][:2]
    path = tmp_path / "x.func.gii"
    sub.to_gifti(sub.get_betas(1, space="fsnative", hemi="R")[:2], path, hemi="R", names=["a", "b"])
    img = nib.load(path)
    np.testing.assert_array_equal(np.stack(img.agg_data()), raw[:, 5:])
    assert [d.meta["Name"] for d in img.darrays] == ["a", "b"]
    assert img.meta["AnatomicalStructurePrimary"] == "CortexRight"

    # values made for both hemispheres are accepted as well
    np.testing.assert_array_equal(np.stack(sub.to_gifti(raw, hemi="lh").agg_data()), raw[:, :5])
    both = dict(roi="A", atlas="demo", space="fsnative")
    one = sub.to_gifti(sub.get_betas(1, **both)[0], hemi="L", roi="A", atlas="demo").agg_data()
    np.testing.assert_array_equal(one, [np.nan, raw[0, 1], raw[0, 2], np.nan, np.nan])
    for mask in (np.arange(9) % 2 == 0, np.arange(4) % 2 == 1):
        hemi = "R" if len(mask) == 4 else None
        values = sub.get_betas(1, space="fsnative", hemi=hemi, mask=mask)[0]
        out = sub.to_gifti(values, hemi="R", mask=mask).agg_data()
        np.testing.assert_array_equal(out, [np.nan, raw[0, 6], np.nan, raw[0, 8]])


def test_to_gifti_fslr(sub, dataset):
    raw = dataset[1][1]["fsLR"][0]
    expected = np.full(59292, np.nan, dtype=np.float32)
    expected[[0, 5, 6]] = raw[4:7]
    everything = sub.to_gifti(raw, hemi="R", space="fsLR").agg_data()
    np.testing.assert_array_equal(everything, expected)
    kwargs = dict(space="fsLR", structure="cortex", hemi="R")
    np.testing.assert_array_equal(sub.to_gifti(sub.get_betas(1, **kwargs)[0], **kwargs).agg_data(), expected)


@pytest.mark.parametrize("space, n_mesh", [("fsnative", N_VERTICES), ("fsLR", {"L": 59292, "R": 59292})])
def test_to_gifti_of_an_roi_in_one_hemisphere(sub, space, n_mesh):
    """A loop over both hemispheres works; the side without the ROI is empty."""
    kwargs = dict(roi="B_left", atlas="demo", space=space)
    values = sub.get_betas(1, **kwargs)[0]
    left, right = (sub.to_gifti(values, hemi=h, **kwargs).agg_data() for h in "LR")
    np.testing.assert_array_equal(left[~np.isnan(left)], values[~np.isnan(values)])
    assert np.isnan(right).all() and len(right) == n_mesh["R"]


def test_to_gifti_refuses_a_selection_without_cortex(sub):
    for structure in ("THALAMUS_LEFT", "subcortex"):
        n = sub.get_betas(1, space="fsLR", structure=structure, hemi="L").shape[1]
        with pytest.raises(ValueError, match="No cortex"):
            sub.to_gifti(np.zeros(n), hemi="L", space="fsLR", structure=structure)


def test_writers_refuse_values_of_another_selection(sub):
    with pytest.raises(ValueError, match="do not fit"):
        sub.to_gifti(np.zeros(3), hemi="L")
    with pytest.raises(ValueError, match="hemi must be"):
        sub.to_gifti(np.zeros(9))
    with pytest.raises(ValueError, match="needs space"):
        sub.to_gifti(np.zeros(17), hemi="L", space="T1w")
    with pytest.raises(ValueError, match="names"):
        sub.to_gifti(np.zeros(9), hemi="L", names=["a", "b"])
    with pytest.raises(ValueError, match="13"):
        sub.to_cifti(np.zeros(12))


def test_to_nifti_takes_the_atlas(sub, dataset):
    values = sub.get_betas(1, roi="A", atlas="manual_retinotopy")[0]
    data = sub.to_nifti(values, roi="A", atlas="manual_retinotopy").get_fdata().ravel()
    np.testing.assert_allclose(data[[7, 9]], values)


def test_group_forwards_the_keywords(dataset):
    group = AOTGroup([1], config=Config(root_dir=dataset[0]))
    raw = dataset[1][2]["fsLR"]
    kwargs = dict(space="fsLR", structure="cortex", hemi="R")
    np.testing.assert_array_equal(group.get_betas(2, **kwargs)[1], raw[:, 4:7])
    np.testing.assert_allclose(group.get_betas(2, zscore=True, **kwargs)[1], _z(raw)[:, 4:7], atol=2e-5)
    np.testing.assert_array_equal(group.get_run_betas(2, 1, zscore=False, **kwargs)[1], raw[:72, 4:7])
    assert group.get_video_betas(200, **kwargs)[1].shape == (3,)


# ----- the real data --------------------------------------------------------


def _video_seen_in(sub, n_runs):
    """A (video, direction) whose two viewings span ``n_runs`` runs, from a later session."""
    t = sub.trial_table()
    spread = t[~t.is_blank & (t.ses > 4)].groupby(["video", "direction"]).run.nunique()
    video, direction = spread[spread == n_runs].index[0]
    rows = t[(t.video == video) & (t.direction == direction)]
    return int(video), direction, list(zip(rows.ses, rows.beta_index.astype(int)))


@pytest.mark.cluster
@pytest.mark.parametrize("subject, n_runs", [(1, 2), (6, 2), (6, 1)])
def test_real_volume_video_betas(aot_config, subject, n_runs):
    """Raw video betas are the session volumes; z-scoring them gives the per-video file."""
    sub = AOTSubject(subject, config=aot_config)
    video, direction, at = _video_seen_in(sub, n_runs)
    raw = sub.get_video_betas(video, direction, roi="V1v", zscore=False)
    sessions = {ses: sub.get_betas(ses, roi="V1v") for ses, _ in at}
    np.testing.assert_array_equal(raw, np.stack([sessions[ses][i] for ses, i in at]))

    from_raw = np.stack([(raw[k] - sessions[ses].mean(0)) / sessions[ses].std(0) for k, (ses, _) in enumerate(at)])
    from_file = sub.get_video_betas(video, direction, roi="V1v")
    np.testing.assert_allclose(from_raw, from_file, atol=1e-4)
    # the two viewings are different enough that swapping them would show
    assert np.abs(from_raw[::-1] - from_file).max() > 0.5


@pytest.mark.cluster
@pytest.mark.parametrize("subject", [1, 6])
def test_real_viewings_share_one_session(aot_config, subject):
    """All four viewings of a video fall in one session, as the docstrings say."""
    t = AOTSubject(subject, config=aot_config).trial_table()
    assert t[~t.is_blank].groupby("video").ses.nunique().eq(1).all()


@pytest.mark.cluster
def test_real_trials_are_numbered_as_in_the_gaze_index(aot_config):
    sub = AOTSubject(6, config=aot_config)
    if not sub.has_eye_tracking():
        pytest.skip("no eye tracking for this subject")
    index = sub.eyetracking.read_trial_index()
    index = index[index["sub"] == 6]
    both = sub.trial_table().merge(index, on=["ses", "run", "trial", "trial_nr"], suffixes=("", "_eye"))
    assert len(both) == len(index)
    shown = both[~both.is_blank]
    assert (shown.video == shown.video_eye).all() and (shown.direction == shown.direction_eye).all()


@pytest.mark.cluster
def test_real_volume_session_and_run(aot_config):
    sub = AOTSubject(6, config=aot_config)
    path = sub.glmsingle.get_session_betas_path(6, 3, zscore=True)
    mask = sub.get_roi_mask("V1v")
    stored = np.asarray(nib.load(path).dataobj, dtype=np.float32)[mask].T
    z = sub.get_betas(3, roi="V1v", zscore=True)
    np.testing.assert_array_equal(z, stored)
    raw = sub.get_betas(3, roi="V1v")
    np.testing.assert_allclose((raw - raw.mean(0)) / raw.std(0), z, atol=1e-4)

    rows = sub.trial_info(ses=3, run=4)
    index = rows[~rows.is_blank].beta_index.astype(int)
    assert index.tolist() == list(range(216, 288))
    np.testing.assert_array_equal(sub.get_run_betas(3, 4, roi="V1v", zscore=False), raw[index])
    np.testing.assert_array_equal(sub.get_run_betas(3, 4, roi="V1v"), z[index].astype(np.float32))


@pytest.mark.cluster
@pytest.mark.parametrize("resolution", ["2p0mm", "1p25mm"])
def test_real_roi_mask_is_on_the_grid_of_the_betas(aot_config, resolution):
    sub = AOTSubject(6, config=aot_config, resolution=resolution)
    for hemi in (None, "L"):
        stored = sub.roi.read_mask(6, "V1v", space="T1w", res=resolution, hemi=hemi)
        mask = sub.get_roi_mask("V1v", hemi=hemi)
        np.testing.assert_array_equal(mask, stored & sub.get_brain_mask())
        assert mask.any()


@pytest.mark.cluster
def test_real_fsnative(aot_config):
    sub = AOTSubject(6, config=aot_config)
    folder = aot_config.path("glmsingle").parent / FSNATIVE / "sub-006"
    video, direction, at = _video_seen_in(sub, 2)
    truth = {
        ses: np.concatenate([
            nib.load(folder / f"ses-{ses:02d}/{h}.betas.mgh").get_fdata(dtype=np.float32)[:, 0, 0, :]
            for h in ("lh", "rh")
        ]).T
        for ses, _ in at
    }
    ses, first = at[0]
    np.testing.assert_array_equal(sub.get_betas(ses, space="fsnative"), truth[ses])
    np.testing.assert_array_equal(
        sub.get_video_betas(video, direction, space="fsnative", zscore=False),
        np.stack([truth[s][i] for s, i in at]),
    )
    run = sub.trial_info(ses=ses).set_index("beta_index").loc[first].run
    rows = sub.trial_info(ses=ses, run=run)
    index = rows[~rows.is_blank].beta_index.astype(int)
    np.testing.assert_array_equal(
        sub.get_run_betas(ses, run, space="fsnative", zscore=False), truth[ses][index]
    )

    annot = aot_config.path("roi") / "sub-006/fsnative/atlas-wang_2015/annot/sub-006_atlas-wang_2015_hemi-L.annot"
    labels, _, names = nib.freesurfer.read_annot(annot)
    v1v = np.flatnonzero(labels == names.index(b"V1v"))
    z = sub.get_betas(ses, space="fsnative", roi="V1v", hemi="L", zscore=True)
    left = truth[ses][:, v1v].astype(float)
    ok = left.std(0) > 0
    np.testing.assert_allclose(z[:, ok], ((left - left.mean(0)) / left.std(0))[:, ok], atol=1e-4)
    assert z.shape == (720, len(v1v)) and ok.mean() > 0.9


@pytest.mark.cluster
def test_real_fslr(aot_config):
    sub = AOTSubject(6, config=aot_config)
    video, direction, at = _video_seen_in(sub, 2)
    truth = {
        ses: nib.load(sub.cifti.get_betas_path(6, ses)).get_fdata(dtype=np.float32) for ses, _ in at
    }
    np.testing.assert_array_equal(
        sub.get_video_betas(video, direction, space="fsLR", zscore=False),
        np.stack([truth[ses][i] for ses, i in at]),
    )
    ses, index = at[1]
    np.testing.assert_array_equal(sub.get_betas(ses, space="fsLR"), truth[ses])
    z = sub.get_betas(ses, space="fsLR", zscore=True)
    has_data = ~np.isnan(truth[ses]).any(axis=0)
    np.testing.assert_array_equal(np.isnan(z).any(axis=0), ~has_data)
    np.testing.assert_allclose(z[:, has_data].mean(axis=0, dtype=float), 0, atol=1e-5)
    np.testing.assert_allclose(z[:, has_data].std(axis=0, dtype=float), 1, atol=1e-5)
    np.testing.assert_array_equal(sub.get_video_betas(video, direction, space="fsLR")[1], z[index])

    hippocampus = sub.get_betas(ses, space="fsLR", structure="HIPPOCAMPUS_LEFT")
    where = sub.grayordinates().select("HIPPOCAMPUS_LEFT")
    np.testing.assert_array_equal(hippocampus, truth[ses][:, where])


@pytest.mark.cluster
def test_real_spaces_have_the_same_trial_order(aot_config):
    """Independent of the trial files: all spaces show the same trial-to-trial signal.

    The means over an area come from different files, so a shifted trial axis in
    one of them would destroy their correlation.
    """
    def assert_same_trials(a, b):
        assert np.corrcoef(a, b)[0, 1] > 0.95
        assert abs(np.corrcoef(a[1:], b[:-1])[0, 1]) < 0.7

    sub = AOTSubject(6, config=aot_config)
    volume = sub.get_betas(5, roi=["V1v", "V1d"], zscore=True).mean(axis=1)
    surface = np.nanmean(sub.get_betas(5, space="fsnative", roi=["V1v", "V1d"], zscore=True), axis=1)
    assert_same_trials(volume, surface)
    for hemi in "LR":
        fsnative = np.nanmean(sub.get_betas(5, space="fsnative", hemi=hemi, zscore=True), axis=1)
        fslr = np.nanmean(
            sub.get_betas(5, space="fsLR", structure="cortex", hemi=hemi, zscore=True), axis=1)
        assert_same_trials(fsnative, fslr)


@pytest.mark.cluster
@pytest.mark.parametrize("subject", [1, 4, 6])
def test_real_roi_means_agree_between_fslr_and_fsnative(aot_config, subject):
    """The labels in fsLR cover the same cortex as the subject's own surface labels.

    Over all eight subjects the lowest correlation in this session was 0.993 for
    these ROIs. It is lower in V1 and for ROIs of a few vertices.
    """
    sub = AOTSubject(subject, config=aot_config)
    areas = [("wang_2015", "hV4", "L"), ("wang_2015", "hV4", "R"), ("rosenke_2021", "hMT", "L"),
             ("glasser_2016", "L_FFC_ROI", "L"), ("fs_aparc_dk", "cuneus", "L"), ("fs_aparc_dk", "cuneus", "R"),
             ("fs_aparc_a2009s", "G_oc_temp_lat_fusifor", "R")]
    fslr, fsnative = (
        [np.nanmean(sub.get_betas(5, space=space, atlas=a, roi=r, hemi=h), axis=1) for a, r, h in areas]
        for space in ("fsLR", "fsnative"))
    r = np.corrcoef(fslr, fsnative)[:len(areas), len(areas):]
    assert np.diag(r).min() > 0.99
    assert (r.argmax(axis=1) == np.arange(len(areas))).all()      # also not the other hemisphere

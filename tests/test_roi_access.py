"""Tests for ROIAccess — manifest discovery, path resolution and reads."""

import nibabel as nib
import numpy as np
import pytest
import yaml
from nibabel.cifti2 import BrainModelAxis, LabelAxis

from AOTaccess.cifti_access import CiftiAccess
from AOTaccess.roi_access import ROIAccess
from AOTaccess.errors import DataNotFoundError, EmptyROIError
from AOTaccess.grayordinates import Grayordinates


def test_discovery_from_synthetic_manifest(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    assert r.atlases() == ["demo", "seg"]
    assert r.rois() == ["AAA", "SSS"]
    assert r.rois(subject="sub-001") == ["AAA", "SSS"]
    assert "balanced" in r.conservativeness_levels()


def test_atlas_rois_partitions_the_pooled_roi_list(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    # rois() pools names across atlases; atlas_rois() is per-atlas
    assert r.atlas_rois("demo") == ["AAA"]
    assert r.atlas_rois("seg") == ["SSS"]


def test_default_resolution_is_space_aware(synthetic_roi):
    """MNI is built at 1p25mm only; subject-native prefers 2p0mm."""
    r = ROIAccess(root_dir=synthetic_roi)
    assert "res-1p25mm" in r.mask_path(1, "AAA", atlas="demo", space="MNI").parts
    assert "res-2p0mm" in r.mask_path(1, "AAA", atlas="demo", space="T1w").parts
    # the MNI default now resolves to a real file rather than a dead path
    assert r.read_mask(1, "AAA", atlas="demo", space="MNI").sum() > 0


def _edit_manifest(root, edit):
    path = root / "derivatives/roi/MANIFEST.yaml"
    manifest = yaml.safe_load(path.read_text())
    edit(manifest)
    path.write_text(yaml.safe_dump(manifest))


def test_the_mni_template_is_the_one_of_the_store(synthetic_roi):
    """A template the store does not hold is an error, whatever it was built in before."""
    old, new = "MNI152NLin2009cAsym", "MNI152NLin6Asym"
    for held, other in ((old, new), (new, old)):
        _edit_manifest(synthetic_roi, lambda m: m.update(spaces=["fsnative", held]))
        r = ROIAccess(root_dir=synthetic_roi)
        expected = r.mask_path(1, "AAA", atlas="demo", space="MNI")
        assert r.mask_path(1, "AAA", atlas="demo", space=held) == expected
        assert r.available_atlases(1, space=held) == ["demo"]
        with pytest.raises(ValueError, match=f"{other}.*{held}"):
            r.mask_path(1, "AAA", atlas="demo", space=other)


def test_group_maps_default_to_the_resolution_of_the_store(synthetic_roi):
    template = {"template": "group/{atlas}_{hemi}_{roi}_{res}_{cons}.nii.gz",
                "parameters": ["atlas", "hemi", "roi", "res", "cons"]}

    def edit(manifest):
        manifest["resolutions"]["mni"] = ["1p6mm"]
        for kind in ("probseg", "majority"):
            manifest["path_templates"][f"group_mni_{kind}_per_hemi"] = template

    _edit_manifest(synthetic_roi, edit)
    r = ROIAccess(root_dir=synthetic_roi)
    for path in (r.group_probseg_path, r.group_majority_path):
        assert path("AAA", "lh", atlas="demo").name == "demo_L_AAA_1p6mm_balanced.nii.gz"
        assert "1p25mm" in path("AAA", "L", atlas="demo", res="1p25mm").name


def test_unknown_atlas_lists_the_atlases(synthetic_roi):
    _edit_manifest(synthetic_roi, lambda m: m["path_templates"].update(fsnative_surface_label={
        "template": "{sub}_{atlas}_{hemi}_{roi}.label.gii", "parameters": ["sub", "atlas", "hemi", "roi"]}))
    r = ROIAccess(root_dir=synthetic_roi)
    for call in (
        lambda: r.atlas_rois("wang"),
        lambda: r.read_mask(1, "AAA", atlas="wang"),
        lambda: r.read_surface_label(1, "AAA", "L", atlas="wang"),
    ):
        with pytest.raises(ValueError, match="'wang'.*demo.*seg"):
            call()


def test_default_cons_falls_back_to_an_atlas_sole_level(synthetic_roi):
    """'seg' ships only cons-labels; 'demo' keeps 'balanced'."""
    r = ROIAccess(root_dir=synthetic_roi)
    assert r.available_cons(1, "seg") == ["labels"]
    assert r.available_cons(1, "demo") == ["balanced"]
    assert "cons-labels" in r.mask_path(1, "SSS", atlas="seg").parts
    assert "cons-balanced" in r.mask_path(1, "AAA", atlas="demo").parts
    assert r.read_mask(1, "SSS", atlas="seg").sum() > 0


def test_explicit_res_and_cons_still_win(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    p = r.mask_path(1, "AAA", atlas="demo", space="T1w",
                    res="1p25mm", cons="balanced")
    assert "res-1p25mm" in p.parts


def test_partial_listing_does_not_masquerade_as_a_sole_level(synthetic_roi):
    """A half-written res dir must not redirect the read to another level.

    The store is rebuilt in place, so one resolution can list a single
    level while the atlas really ships several. Corroborating across the
    atlas's resolutions keeps 'balanced' as the default.
    """
    demo = synthetic_roi / "derivatives/roi/sub-001/fsnative_volume/atlas-demo"
    # res-1p25mm is mid-write and shows only 'strict'
    (demo / "res-1p25mm" / "cons-strict").mkdir(parents=True)

    r = ROIAccess(root_dir=synthetic_roi)
    assert r.available_cons(1, "demo", res="1p25mm") == ["strict"]
    # ... but the default still resolves to balanced, not strict
    assert "cons-balanced" in r.mask_path(1, "AAA", atlas="demo").parts


def test_ambiguous_cons_raises_instead_of_guessing(synthetic_roi):
    """Several non-preferred levels and no 'balanced' — do not pick one."""
    demo = synthetic_roi / "derivatives/roi/sub-001/fsnative_volume/atlas-demo"
    for level in ("strict", "liberal"):
        (demo / "res-2p0mm" / f"cons-{level}").mkdir(parents=True)
    for stale in (demo / "res-2p0mm").glob("cons-balanced"):
        for f in stale.iterdir():
            f.unlink()
        stale.rmdir()

    r = ROIAccess(root_dir=synthetic_roi)
    with pytest.raises(ValueError, match="pass cons= explicitly"):
        r.mask_path(1, "AAA", atlas="demo")


def test_empty_listing_is_not_cached(synthetic_roi):
    """A momentarily absent atlas dir must not be remembered as empty."""
    r = ROIAccess(root_dir=synthetic_roi)
    assert r.available_cons(1, "later") == []

    built = (synthetic_roi / "derivatives/roi/sub-001/fsnative_volume"
             / "atlas-later/res-2p0mm/cons-balanced")
    built.mkdir(parents=True)
    assert r.available_cons(1, "later") == ["balanced"]


def test_first_build_partial_atlas_does_not_substitute_a_wrong_level(
    synthetic_roi,
):
    """The whole atlas is mid-write, at every resolution.

    The toolchain writes cons dirs in order (strict first), so a
    first-ever build passes through a window where an atlas shows only
    'strict'. That must not read as an atlas that ships one level:
    'strict' co-occurs with 'balanced' elsewhere in the store, so it is
    an ordinary alternative, not an exclusive one.
    """
    vol = synthetic_roi / "derivatives/roi/sub-001/fsnative_volume"
    (vol / "atlas-fresh/res-2p0mm/cons-strict").mkdir(parents=True)
    (vol / "atlas-demo/res-2p0mm/cons-strict").mkdir(parents=True)
    _edit_manifest(synthetic_roi, lambda m: m["atlases"].update(fresh={"rois": ["AAA"]}))

    r = ROIAccess(root_dir=synthetic_roi)
    assert r.available_cons(1, "fresh") == ["strict"]
    # falls back to the preferred level -> loud path-not-found, not a
    # silently tighter mask
    assert "cons-balanced" in r.mask_path(1, "AAA", atlas="fresh").parts
    with pytest.raises(DataNotFoundError):
        r.read_mask(1, "AAA", atlas="fresh")

    # ... while a genuinely exclusive level is still substituted
    assert "cons-labels" in r.mask_path(1, "SSS", atlas="seg").parts


def test_refresh_drops_cached_listings(synthetic_roi):
    """A process that read mid-build must be able to recover."""
    r = ROIAccess(root_dir=synthetic_roi)
    partial = (synthetic_roi / "derivatives/roi/sub-001/fsnative_volume"
               / "atlas-demo/res-2p0mm/cons-strict")
    partial.mkdir(parents=True)
    assert set(r.available_cons(1, "demo")) == {"balanced", "strict"}

    (partial.parent / "cons-liberal").mkdir()
    assert set(r.available_cons(1, "demo")) == {"balanced", "strict"}  # cached
    r.refresh()
    assert set(r.available_cons(1, "demo")) == {
        "balanced", "strict", "liberal"
    }


def test_availability_queries(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    assert r.available_atlases(1) == ["demo", "seg"]
    assert r.available_atlases(1, space="MNI") == ["demo"]
    assert r.available_resolutions(1, atlas="demo") == ["2p0mm"]
    assert r.available_atlases("sub-999") == []


def test_provenance_and_build_status(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    prov = r.provenance()
    assert prov["manifest_schema_version"] == "1.1.0"
    assert prov["generated_by"] == "aot_rois 0.1.0"
    assert r.schema_version() == (1, 1, 0)
    assert r.is_complete() is True
    assert r.failed_outputs() == []
    assert r.build_warnings() == [
        {"code": "validation", "message": "1 check failed"}
    ]
    assert r.cons_info("labels")["description"] == "seg-only"


def test_build_status_absent_from_older_manifests(synthetic_roi):
    """A manifest predating the 1.1.0 keys must not raise."""
    path = synthetic_roi / "derivatives/roi/MANIFEST.yaml"
    manifest = yaml.safe_load(path.read_text())
    del manifest["build_status"]
    del manifest["manifest_schema_version"]
    path.write_text(yaml.safe_dump(manifest))

    r = ROIAccess(root_dir=synthetic_roi)
    assert r.build_status() == {}
    assert r.build_warnings() == []
    assert r.failed_outputs() == []
    assert r.is_complete() is False
    assert r.schema_version() is None


def test_unknown_subject_raises_data_not_found(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    with pytest.raises(DataNotFoundError, match="not in the ROI library"):
        r.rois(subject=999)


def test_read_mask_synthetic(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    mask = r.read_mask(
        1, "AAA", atlas="demo", space="MNI", res="1p25mm", cons="balanced"
    )
    assert mask.dtype == bool
    assert mask.sum() > 0


def test_missing_mask_raises_data_not_found(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    with pytest.raises(DataNotFoundError):
        r.read_mask(1, "AAA", atlas="demo", space="MNI", res="9mm", cons="balanced")


def test_resolve_validates_template_parameters(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    with pytest.raises(ValueError):
        # missing roi / res / cons
        r.resolve("mni_volume_mask_bilateral", sub=1, atlas="demo")


def test_unknown_template_raises(synthetic_roi):
    r = ROIAccess(root_dir=synthetic_roi)
    with pytest.raises(KeyError):
        r.resolve("not_a_template", sub=1)


# ----- ROIs that are empty or absent -------------------------------------------


@pytest.fixture
def library_2(synthetic_roi):
    """A manifest 2.0: 'surf' and 'surf2' share the name X, and 'seg' is a volume."""
    def files(atlas, roi, template, hemis, **more):
        return [{"atlas": atlas, "roi": roi, "hemi": h, "template": template, **more} for h in hemis]

    def edit(manifest):
        both = {"L": ["X", "Y", "Z"], "R": ["X", "Y"]}
        manifest["manifest_schema_version"] = "2.0.0"
        manifest["atlases"] = {
            "surf": {"rois": ["X", "Y", "Z"], "rois_by_hemi": both},
            "surf2": {"rois": ["X"], "rois_by_hemi": {"L": ["X"], "R": ["X"]}},
            "drawn": {"rois": ["D"], "rois_by_hemi": {"L": ["D"], "R": ["D"]}},
            "seg": {"rois": ["S", "T"], "rois_by_hemi": {"L": [], "R": [], "bilateral": ["S", "T"]}},
        }
        manifest["rois"] = {r: {} for r in "XYZDST"}
        for spec in manifest["path_templates"].values():
            spec["atlases"] = ["surf", "surf2", "drawn", "seg"]
        manifest["path_templates"]["fsnative_surface_label"] = {
            "template": "sub-{sub}/fsnative/{atlas}_{hemi}_{roi}.label.gii",
            "parameters": ["sub", "atlas", "hemi", "roi"], "atlases": ["surf", "surf2", "drawn"]}
        manifest["path_templates"]["group_mni_majority_per_hemi"] = {
            "template": "group/{atlas}_{hemi}_{roi}_{res}_{cons}.nii.gz",
            "parameters": ["atlas", "hemi", "roi", "res", "cons"], "atlases": ["surf"]}
        volume = "fsnative_volume_mask_bilateral"
        manifest["subjects"] = {"sub-001": {
            "rois": list("XYZST"),
            "missing_rois": {"X": "surf: empty in every file", "Y": "surf: empty at 2 mm",
                             "Z": "surf: empty in every file", "D": "drawn: no files",
                             "S": "seg: empty at 2 mm", "T": "seg: no files"},
            "empty_outputs": files("surf", "X", "fsnative_surface_label", "LR")
            + files("surf", "Y", "fsnative_surface_label", "R")
            + files("surf", "Y", volume, ["bilateral"], res="2p0mm", cons=["balanced"])
            + files("surf", "Z", "fsnative_surface_label", "L")
            + files("seg", "S", volume, ["bilateral"], res="2p0mm", cons=["labels"]),
            "absent_outputs": [f for res in ("1p25mm", "2p0mm")
                               for f in files("seg", "T", volume, ["bilateral"], res=res, cons=["labels"])],
            "absent_atlases": ["drawn"],
        }}

    _edit_manifest(synthetic_roi, edit)
    return ROIAccess(root_dir=synthetic_roi)


def test_only_rois_without_any_voxel_are_missing(library_2):
    r = library_2
    assert set(r.missing_rois(1, "surf")) == {"X", "Z"}              # Y has vertices on the left
    assert r.missing_rois(1, "surf2") == {}
    assert r.missing_rois(1, "seg") == {"T": "seg: no files"}        # S has voxels at 1.25 mm
    assert set(r.missing_rois(1, "drawn")) == {"D"}
    assert set(r.missing_rois(1)) == {"Z", "D", "T"}                 # X exists in surf2
    assert r.rois(subject=1) == ["X", "Y", "S"]
    assert r.atlas_rois("surf") == ["X", "Y", "Z"]
    assert r.atlas_rois("surf", subject=1) == ["Y"]
    assert r.atlas_rois("surf2", subject=1) == ["X"]
    assert r.atlas_rois("drawn", subject=1) == []


def test_missing_rois_of_an_older_manifest(synthetic_roi):
    """Version 1 lists the ROIs without files, and nothing about empty ones."""
    _edit_manifest(synthetic_roi, lambda m: m["subjects"]["sub-001"].update(missing_rois={"SSS": "not drawn"}))
    r = ROIAccess(root_dir=synthetic_roi)
    assert r.missing_rois(1) == r.missing_rois(1, "seg") == {"SSS": "not drawn"}
    assert r.missing_rois(1, "demo") == {}
    assert r.rois(subject=1) == ["AAA"] and r.atlas_rois("seg", subject=1) == []


def test_an_empty_file_is_an_error_with_the_reason(library_2):
    r = library_2
    volume = nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), np.eye(4))
    label = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.zeros(4, np.int32), datatype="NIFTI_TYPE_INT32")])
    for path, image, read in (
        (r.mask_path(1, "Y", atlas="surf"), volume, lambda: r.read_mask(1, "Y", atlas="surf")),
        (r.surface_label_path(1, "Y", "R", atlas="surf"), label,
         lambda: r.read_surface_label(1, "Y", "R", atlas="surf")),
        (r.group_majority_path("Y", "L", atlas="surf"), volume,
         lambda: r.read_group_majority("Y", "L", atlas="surf")),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with pytest.raises(DataNotFoundError, match="not found") as error:
            read()
        assert not isinstance(error.value, EmptyROIError)
        nib.save(image, str(path))
        with pytest.raises(EmptyROIError, match=f"Y .atlas surf. in .*{path.name}") as error:
            read()
        assert ("surf: empty at 2 mm" in str(error.value)) == ("group" not in str(path))
    with pytest.raises(DataNotFoundError, match="not found(.|\n)*T: seg: no files"):
        r.read_mask(1, "T", atlas="seg")


def test_an_atlas_without_files_of_a_kind(library_2):
    with pytest.raises(ValueError, match="'seg' has no 'fsnative_surface_label' files.*'surf', 'surf2'"):
        library_2.read_surface_label(1, "S", "L", atlas="seg")


@pytest.mark.cluster
def test_real_manifest_lists_known_atlases(aot_config):
    r = ROIAccess(config=aot_config)
    assert "wang_2015" in r.atlases()
    assert "V1v" in r.rois()


@pytest.mark.cluster
def test_real_mask_on_epi_grid(aot_config):
    r = ROIAccess(config=aot_config)
    mask = r.read_mask(
        1, "V1v", atlas="wang_2015", space="T1w", res="2p0mm", cons="balanced"
    )
    assert mask.shape == (69, 81, 86)
    assert mask.sum() > 0


@pytest.mark.cluster
def test_sub006_is_a_first_class_subject(aot_config):
    """sub-006 joined the ROI library on 2026-08-21."""
    r = ROIAccess(config=aot_config)
    assert "sub-006" in r.subjects()
    for atlas in ("wang_2015", "glasser_2016", "rosenke_2021"):
        assert r.missing_rois(6, atlas) == {}
    # same ROI set as an established subject
    assert set(r.rois(subject=6)) == set(r.rois(subject=5))
    mask = r.read_mask(6, "V1v", atlas="wang_2015", space="T1w", res="2p0mm")
    # sub-006's GLMsingle grid — the mask indexes its betas directly
    assert mask.shape == (65, 75, 86)
    assert mask.sum() > 0


@pytest.mark.cluster
def test_real_empty_rois(aot_config):
    """IPS5 of sub-006 is so small that it has no voxel at 2 mm on the right, but it is there."""
    r = ROIAccess(config=aot_config)
    assert "IPS5" in r.atlas_rois("wang_2015", subject=6)
    with pytest.raises(EmptyROIError, match="IPS5: wang_2015: empty in fsnative volume res-2p0mm"):
        r.read_mask(6, "IPS5", hemi="R")
    assert r.read_mask(6, "IPS5", hemi="L").any()
    assert r.read_mask(6, "IPS5", hemi="R", res="1p25mm").any()
    assert np.any(r.read_surface_label(6, "IPS5", "R"))
    # names that FreeSurfer's DKT atlas does not use, while DK does
    assert set(r.missing_rois(6, "fs_aparc_dkt")) == {"bankssts", "corpuscallosum", "frontalpole", "temporalpole"}
    assert "bankssts" in r.rois(subject=6) and "corpuscallosum" not in r.rois(subject=6)
    # FreeSurfer found these voxels in some subjects only
    for sub in (1, 6):
        assert ("non_WM_hypointensities" in r.atlas_rois("fs_aseg", subject=sub)) == (sub == 1)
    with pytest.raises(DataNotFoundError, match="does not have the ROI"):
        r.read_mask(6, "non_WM_hypointensities", atlas="fs_aseg")


@pytest.mark.cluster
def test_real_defaults_resolve_for_mni_and_aseg(aot_config):
    """The default res/cons must resolve on the real store, not just T1w+wang."""
    r = ROIAccess(config=aot_config)
    assert "space-MNI152NLin6Asym" in r.mask_path(6, "V1v", space="MNI").name
    assert r.read_mask(6, "V1v", space="MNI").shape == (113, 136, 113)
    assert r.available_cons(6, "fs_aseg") == ["labels"]
    assert r.mask_path(6, "Left_Hippocampus", atlas="fs_aseg").exists()


@pytest.mark.cluster
def test_read_group_majority(aot_config):
    r = ROIAccess(config=aot_config)
    m = r.read_group_majority("V1v", hemi="L", atlas="wang_2015")
    assert m.dtype == bool
    assert m.sum() > 0


@pytest.mark.cluster
def test_read_group_fsaverage_probseg(aot_config):
    r = ROIAccess(config=aot_config)
    p = r.read_group_fsaverage_probseg("V1v", hemi="L", atlas="wang_2015")
    # gifti agg_data returns a 1-D ndarray of per-vertex floats
    assert p.ndim == 1 and p.size > 0


@pytest.mark.cluster
def test_group_fsaverage_mpm_path(aot_config):
    r = ROIAccess(config=aot_config)
    p = r.group_fsaverage_mpm_path(hemi="L", atlas="wang_2015")
    assert p.exists()
    assert p.suffix == ".annot"


@pytest.mark.cluster
def test_cifti_dlabel(aot_config):
    r = ROIAccess(config=aot_config)
    p32 = r.cifti_dlabel_path(atlas="wang_2015", den="32k")
    p170 = r.cifti_dlabel_path(atlas="wang_2015", den="170k")
    assert p32.exists() and p170.exists()
    img = r.read_cifti_dlabel(atlas="wang_2015", den="32k")
    assert img.shape[0] >= 1


def test_cifti_dlabel_rejects_bad_density(aot_config):
    pytest.importorskip("nibabel")
    r = ROIAccess(config=aot_config)
    with pytest.raises(ValueError):
        r.cifti_dlabel_path(atlas="wang_2015", den="64k")


# ----- 170k label files ------------------------------------------------------


def _voxels(name, ijk):
    return BrainModelAxis(name=name, voxel=np.array(ijk), affine=np.eye(4), volume_shape=(4, 4, 4))


def _cortex(left, right, n_vertices=59292):
    return (
        BrainModelAxis.from_surface(left, n_vertices, name="CortexLeft")
        + BrainModelAxis.from_surface(right, n_vertices, name="CortexRight")
    )


@pytest.fixture
def write_dlabel(synthetic_roi):
    """Writes the 170k label file of one atlas and adds the atlas to the manifest."""
    path = synthetic_roi / "derivatives/roi/MANIFEST.yaml"
    manifest = yaml.safe_load(path.read_text())
    for den in ("32k", "170k"):
        manifest["path_templates"][f"cifti_{den}_dlabel"] = {
            "template": f"group/{{atlas}}_{den}.dlabel.nii", "parameters": ["atlas"],
        }

    def write(atlas, axis, keys, table, den="170k"):
        manifest["atlases"][atlas] = {"rois": list(table.values())}
        path.write_text(yaml.safe_dump(manifest))
        labels = {0: ("???", (0, 0, 0, 0)), **{k: (n, (1, 0, 0, 1)) for k, n in table.items()}}
        out = synthetic_roi / f"derivatives/roi/group/{atlas}_{den}.dlabel.nii"
        out.parent.mkdir(exist_ok=True)
        data = np.asarray(keys, dtype=np.float32)[None]
        nib.save(nib.Cifti2Image(data, (LabelAxis(["atlas"], [labels]), axis)), str(out))
        return synthetic_roi

    return write


def test_170k_label_file_on_the_32k_mesh_is_refused(write_dlabel):
    axis = _cortex(np.arange(32492), np.arange(32492), 32492)
    keys = np.ones(64984)
    write_dlabel("demo", axis, keys, {1: "A"}, den="32k")
    r = ROIAccess(root_dir=write_dlabel("demo", axis, keys, {1: "A"}))
    with pytest.raises(ValueError, match="demo_170k.*64,984 .*170,494 .*older version"):
        r.read_cifti_dlabel("demo", den="170k")
    assert r.read_cifti_dlabel("demo", den="32k").shape == (1, 64984)


def test_170k_labels_are_matched_by_vertex_and_voxel(write_dlabel):
    """The label file has other locations, in another order, than the betas."""
    space = Grayordinates(
        _cortex([1, 5, 40000], [0, 5]) + _voxels("THALAMUS_LEFT", [[1, 0, 0], [1, 0, 1]])
        + _voxels("BRAIN_STEM", [[0, 0, 0]])
    )
    axis = _voxels("THALAMUS_LEFT", [[1, 0, 0], [1, 0, 1]]) + _cortex([0, 1, 5, 6], [5, 6])
    root = write_dlabel("manual_retinotopy", axis, [0, 2, 1, 1, 2, 1, 2, 1], {1: "V1", 2: "hV-4"})
    r = ROIAccess(root_dir=root)
    # betas order: L1 L5 L40000 R0 R5 thalamus thalamus brainstem
    def mask(*rois):
        return r.read_cifti_mask(rois, space, atlas="manual_retinotopy").tolist()

    assert mask("V1") == [True, False, False, False, False, False, False, False]
    assert mask("hV_4") == [False, True, False, False, True, False, True, False]
    assert mask("V1", "hV-4") == [True, True, False, False, True, False, True, False]
    with pytest.raises(DataNotFoundError, match="V9.*manual_retinotopy_170k"):
        mask("V1", "V9")
    with pytest.raises(DataNotFoundError, match="[?]"):
        mask("???")                                           # the background is not an ROI

    other = write_dlabel("moved", _cortex([1], [0]) + _voxels("THALAMUS_LEFT", [[3, 3, 3]]), [1, 1, 1], {1: "V1"})
    with pytest.raises(ValueError, match="moved_170k.* are not those of 170k data"):
        ROIAccess(root_dir=other).read_cifti_mask(["V1"], space, atlas="moved")


def test_new_atlases_need_only_the_manifest(synthetic_roi):
    path = synthetic_roi / "derivatives/roi/MANIFEST.yaml"
    manifest = yaml.safe_load(path.read_text())
    names = ["manual_retinotopy", "manual_categories", "manual_duration"]
    for name in names:
        manifest["atlases"][name] = {"rois": ["AAA"]}
    manifest["path_templates"]["fsnative_surface_label"] = {
        "template": "sub-{sub}/fsnative/{atlas}_{hemi}_{roi}.label.gii",
        "parameters": ["sub", "atlas", "hemi", "roi"],
    }
    fsaverage = {"template": "sub-{sub}/fsaverage/manual_{hemi}_{roi}.label.gii",
                 "parameters": ["sub", "hemi", "roi"]}
    manifest["path_templates"]["fsaverage_surface_label"] = fsaverage
    path.write_text(yaml.safe_dump(manifest))

    r = ROIAccess(root_dir=synthetic_roi)
    assert set(names) <= set(r.atlases())
    for name in names:
        assert r.atlas_rois(name) == ["AAA"]
        assert f"atlas-{name}" in r.mask_path(1, "AAA", atlas=name).parts
        assert r.surface_label_path(1, "AAA", "L", atlas=name).name == f"{name}_L_AAA.label.gii"
    # today's fsaverage template names one atlas; one that takes {atlas} must work too
    assert r.surface_label_path(1, "AAA", "L", space="fsaverage").name == "manual_L_AAA.label.gii"
    fsaverage["template"] = fsaverage["template"].replace("manual", "{atlas}")
    fsaverage["parameters"].append("atlas")
    path.write_text(yaml.safe_dump(manifest))
    r.refresh()
    p = r.surface_label_path(1, "AAA", "L", atlas="manual_duration", space="fsaverage")
    assert p.name == "manual_duration_L_AAA.label.gii"


@pytest.mark.cluster
@pytest.mark.parametrize("atlas", ["wang_2015", "glasser_2016", "rosenke_2021",
                                   "fs_aparc_dk", "fs_aparc_dkt", "fs_aparc_a2009s"])
def test_real_170k_dlabels_have_the_locations_of_the_betas(aot_config, atlas):
    r = ROIAccess(config=aot_config)
    betas = CiftiAccess(config=aot_config).grayordinates(1)
    published = not atlas.startswith("fs_")
    for sub in [*range(1, 9)] + [None] * published:
        img = r.read_cifti_dlabel(atlas, "170k", sub=sub)
        assert img.shape == (1, 170494) and Grayordinates(img.header.get_axis(1)) == betas
        table = img.header.get_axis(0).label[0]
        names = {name.replace("-", "_") for name, _ in table.values()}
        assert set(r.atlas_rois(atlas)) - {"Medial_wall"} <= names
        # the manifest knows which ROIs have no location in this file
        used = {table[key][0].replace("-", "_") for key in np.unique(img.dataobj) if key}
        assert used == set(r.atlas_rois(atlas, subject=sub))


@pytest.mark.cluster
def test_real_labels_of_subject_and_group_are_alike(aot_config):
    """Most locations agree; if all did, one file would have been copied to the other."""
    r = ROIAccess(config=aot_config)
    for atlas in ("wang_2015", "glasser_2016", "rosenke_2021"):
        own, group = (np.asarray(r.read_cifti_dlabel(atlas, "170k", sub=s).dataobj)[0] for s in (6, None))
        labelled = (own != 0) | (group != 0)
        assert 0.95 < np.mean(own[labelled] == group[labelled]) < 0.99

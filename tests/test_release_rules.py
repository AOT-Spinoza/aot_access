"""Tests for the publication rules (AOTaccess.release)."""

import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from AOTaccess.config import _RELATIVE_LAYOUT, Config
from AOTaccess.errors import ConfigError
from AOTaccess.release.audit import audit, walk
from AOTaccess.release.cli import main
from AOTaccess.release.rules import RULES_FILE, compile_pattern, expand_braces, load_rules


# ---------------------------------------------------------------------------
# patterns
# ---------------------------------------------------------------------------

def test_expand_braces():
    assert expand_braces("a{b,c{d,e}}f") == ["abf", "acdf", "acef"]
    assert expand_braces("{,x/}y") == ["y", "x/y"]
    assert expand_braces("plain") == ["plain"]


@pytest.mark.parametrize("pattern", ["a{b", "a}b"])
def test_unbalanced_braces_raise(pattern):
    with pytest.raises(ConfigError, match="Unbalanced"):
        expand_braces(pattern)


@pytest.mark.parametrize("pattern, path, matches", [
    ("sub-*/x.nii", "sub-001/x.nii", True),
    ("sub-*/x.nii", "sub-001/deep/x.nii", False),       # * stays in one folder
    ("run-??_bold", "run-01_bold", True),
    ("run-??_bold", "run-1/_bold", False),
    ("a/**", "a/b/c", True),
    ("a/**", "a", False),
    ("a/**", "ab/c", False),
    ("**/.DS_Store", ".DS_Store", True),                # **/ is also no folder
    ("**/.DS_Store", "a/b/.DS_Store", True),
    ("**/.DS_Store", "a/b/x.DS_Store", False),
    ("a+b(1).txt", "a+b(1).txt", True),                 # no other special signs
    ("a.txt", "abtxt", False),
])
def test_patterns(pattern, path, matches):
    assert bool(compile_pattern(pattern).match(path)) is matches


# ---------------------------------------------------------------------------
# reading a rule file
# ---------------------------------------------------------------------------

def _write_rules(folder, bids=(), dataset=(), open_points=None, global_rules=(), **replaced):
    """A complete rule file with rules for two stores and none for the others."""
    stores = {name: {"root": root, "rules": []} for name, root in _RELATIVE_LAYOUT.items()}
    stores["bids"]["rules"] = list(bids)
    stores["dataset"]["rules"] = list(dataset)
    data = {"open_points": open_points or {}, "global_rules": list(global_rules), "stores": stores}
    data.update(replaced)
    path = folder / "rules.yml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("rule, message", [
    ({"publish": "*"}, "needs an id"),
    ({"id": "x"}, "either 'publish' or 'exclude'"),
    ({"id": "x", "publish": "*", "exclude": "*", "why": "y"}, "either 'publish' or 'exclude'"),
    ({"id": "x", "exclude": "*"}, "needs a reason"),
    ({"id": "x", "publish": "*", "prune": True}, "only an exclude"),
    ({"id": "x", "publish": "*", "open": "nobody_asked"}, "unknown open point"),
    ({"id": "x", "publish": "*", "open": ["review", "nobody_asked"]}, "unknown open point 'nobody_asked'"),
    ({"id": "x", "publish": "*", "whyy": "typo"}, "unknown keys"),
])
def test_faulty_rules_are_refused(tmp_path, rule, message):
    with pytest.raises(ConfigError, match=message):
        load_rules(_write_rules(tmp_path, bids=[rule], open_points={"review": {"question": "Reviewed?"}}))


def test_double_ids_are_refused(tmp_path):
    rules = [{"id": "x", "publish": "a"}, {"id": "x", "publish": "b"}]
    with pytest.raises(ConfigError, match="used twice"):
        load_rules(_write_rules(tmp_path, bids=rules))


def test_every_store_needs_rules(tmp_path):
    stores = {name: {"root": root, "rules": []} for name, root in _RELATIVE_LAYOUT.items()}
    del stores["roi"]
    with pytest.raises(ConfigError, match="must be those of AOTaccess.config"):
        load_rules(_write_rules(tmp_path, stores=stores))


def test_missing_rule_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="Cannot read"):
        load_rules(tmp_path / "none.yml")


def test_first_matching_rule_decides(tmp_path):
    rules = load_rules(_write_rules(
        tmp_path,
        global_rules=[{"id": "junk", "exclude": "**/.junk", "why": "junk"}],
        bids=[{"id": "bad_run", "exclude": "sub-001/*run-11*", "why": "aborted"},
              {"id": "runs", "publish": "sub-*/*"}],
    ))
    assert rules.classify("bids/aot/sub-001/run-11_bold").id == "bad_run"
    assert rules.classify("bids/aot/sub-002/run-11_bold").id == "runs"
    assert rules.classify("bids/aot/sub-002/.junk").id == "junk"
    assert rules.classify("bids/aot/other") is None              # nothing is published unasked
    assert rules.classify("somewhere/else") is None


# ---------------------------------------------------------------------------
# the packaged rules
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def packaged():
    return load_rules()


MAIN = "bids/aot/sub-001/ses-05/func/sub-001_ses-05_task-AOT_"
DERIVATIVES = "derivatives/"


@pytest.mark.parametrize("path, action, rule_id", [
    (MAIN + "rec-nordicstc_run-05_part-mag_bold.nii.gz", "publish", "bold"),
    (MAIN + "run-05_events.tsv", "publish", "design"),
    (MAIN + "rec-nordicstc_run-55_part-mag_bold.nii.gz", "exclude", "extra_runs"),
    (MAIN + "run-66_events.tsv", "exclude", "extra_runs"),
    ("bids/aot/sub-003/ses-02/func/sub-003_ses-02_task-AOT_run-11_events.tsv", "exclude", "extra_runs"),
    ("bids/aot/sub-099/ses-01/func/x_bold.nii.gz", "exclude", "pilot_subjects"),
    ("bids/aot/sub-001/ses-01/beh/sub-001_ses-01_task-memory_run-01_events.tsv", "publish", "memory_task"),
    ("bids/bidsfilter.json", "exclude", "bids_filters"),
    (DERIVATIVES + "glmsingle/per_session/sub-001/ses-01/glmsingle_raw/res-2p0mm/TYPED.npy",
     "exclude", "raw_models"),
    (DERIVATIVES + "glmsingle/per_video/sub-001/space-T1w_res-2p0mm/rv/"
     "sub-001_space-T1w_res-2p0mm_model-TYPED_desc-0001betaszscore.nii.gz", "publish", "video_betas"),
    (DERIVATIVES + "glmsingle/surface/fsLR_den-59k_x/sub-001/ses-01/any.func.gii", "exclude", "fslr_gifti"),
    (DERIVATIVES + "glmsingle/per_session/sub-001/ses-fLocDur/per_video/fLoc/a_betaszscore.nii.gz",
     "exclude", "mislabelled_flocdur"),
    (DERIVATIVES + "glmsingle/cifti/sub-001/ses-01/func/x_bold.dscalar.nii", "publish", "cifti_betas"),
    (DERIVATIVES + "localizers/prf_bu/manifest.yaml", "exclude", "prf_backup"),
    (DERIVATIVES + "localizers/prf/manifest.yaml", "publish", "prf"),
    (DERIVATIVES + "localizers/floc/manifest.yaml", "publish", "records"),
    (DERIVATIVES + "aot_prep/sub-002/ses-fLocDur/func/.sub-002_bold.nii.gz.a1B2c3", "exclude", "partial_copies"),
    (DERIVATIVES + "stimuli/rescaled_final/0001_rv.mp4", "publish", "clips"),
    (DERIVATIVES + "stimuli/annotations/0001_rv.mp4/behavior_sdt/behavior_sdt.yaml", "publish", "annotations"),
    (DERIVATIVES + "stimuli/raw/a.mp4", "exclude", "stimulus_sources"),
    (DERIVATIVES + "roi/sub-001/.DS_Store", "exclude", "macos_files"),
    (DERIVATIVES + "roi/index.tsv", "publish", "dataset_files"),
    (DERIVATIVES + "roi/_logs/build_2026-12-25.log", "exclude", "backups_and_caches"),
    (DERIVATIVES + "roi/_logs/state/sub-001.json", "exclude", "backups_and_caches"),
    (DERIVATIVES + "roi/group/cifti/atlas-wang_2015/group_space-fsLR170k_atlas-wang_2015_dlabel.nii",
     "publish", "group"),
    (DERIVATIVES + "roi/sub-001/cifti/atlas-fs_aparc_dk/x_dlabel.json", "publish", "cifti"),
    (DERIVATIVES + "roi/sub-001/fsnative/atlas-wang_2015/annot/x.json", "publish", "subjects"),
    ("private/anything", "exclude", "private"),
    ("sourcedata/sub-001/x.PAR", "exclude", "sourcedata"),
    ("temp/x", "exclude", "working_folders"),
])
def test_packaged_rules(packaged, path, action, rule_id):
    rule = packaged.classify(path)
    assert (rule.action, rule.id) == (action, rule_id)


@pytest.mark.parametrize("path", [
    "new_folder/file.txt",
    DERIVATIVES + "new_store/x.nii.gz",
    "bids/aot/sub-001/ses-01/func/notes.docx",
    # a new head image has to be reviewed first
    DERIVATIVES + "anat-3T/sub-001/fiducial/sub-001_ses-3Tanat_T1w_new.nii.gz",
    DERIVATIVES + "freesurfer_AOT/sub-001/mri/T1.auto.mgz",
    DERIVATIVES + "freesurfer_AOT/sub-001/surf/lh.seghead",
    DERIVATIVES + "freesurfer_AOT/sub-006/surf/lh.seghead",
    DERIVATIVES + "pycortex/db/sub-001/anatomicals/raw_2p0mm.nii.gz",
    DERIVATIVES + "glmsingle/per_session/sub-001/ses-01/scratch.npy",
    DERIVATIVES + "roi/build.log",
    DERIVATIVES + "roi/group/new_maps/x.nii.gz",
])
def test_new_files_are_unclassified(packaged, path):
    assert packaged.classify(path) is None


def test_only_blocking_points_hold_files_back(packaged):
    events = packaged.classify(MAIN + "run-05_events.tsv")
    assert events.open == ("internal_paths",) and packaged.is_publishable(events)
    sidecar = packaged.classify("bids/aot/task-AOT_bold.json")
    assert sidecar.open == ("scanner_details",) and packaged.is_publishable(sidecar)
    bold = packaged.classify(MAIN + "rec-nordic_run-05_part-mag_bold.nii.gz")
    assert bold.open == ("recording_review", "bold_variants")      # one of the two blocks
    assert not packaged.is_publishable(bold)
    assert not packaged.is_publishable(None)


BIDS = "bids/aot/"
FREESURFER = DERIVATIVES + "freesurfer_AOT/"
ANAT_3T = DERIVATIVES + "anat-3T/"
ANAT_7T = DERIVATIVES + "anat-7T/"


@pytest.mark.parametrize("point, path", [
    ("image_review", BIDS + "sub-001/ses-3Tanat/anat/sub-001_ses-3Tanat_run-01_T1w.nii.gz"),
    ("image_review", BIDS + "sub-008/ses-3Tanat/anat/sub-008_ses-3Tanat_FLAIR.nii.gz"),
    ("image_review", BIDS + "sub-004/ses-AOTanat/anat/sub-004_ses-AOTanat_acq-MEGRE_echo-1_part-phase_T2starw.nii.gz"),
    ("image_review", BIDS + "sub-004/ses-AOTanat/anat/sub-004_ses-AOTanat_MIP_acq-TOFMRA_angio.nii.gz"),
    ("image_review", BIDS + "sub-002/ses-anat/anat/sub-002_ses-anat_run-01_acq-MP2RAGE_T1w.nii.gz"),
    ("image_review", BIDS + "sub-001/ses-07/fmap/sub-001_ses-07_rec-original_run-01_part-mag_phasediff.nii.gz"),
    ("image_review", BIDS + "sub-001/ses-07/fmap/sub-001_ses-07_rec-original_run-01_part-phase_phasediff.nii.gz"),
    # not to be caught by the rule for the whole session
    ("image_review", BIDS + "sub-003/ses-pRF1p6/fmap/sub-003_ses-pRF1p6_rec-original_run-01_part-mag_phasediff.nii.gz"),
    # a sidecar waits with its image
    ("image_review", BIDS + "sub-001/ses-3Tanat/anat/sub-001_ses-3Tanat_run-01_T1w.json"),
    ("image_review", BIDS + "sub-003/ses-AOTanat/fmap/sub-003_ses-AOTanat_acq-phdiff_run-01_part-mag_phasediff.json"),
    ("recording_review", MAIN + "rec-original_run-05_part-phase_bold.json"),
    ("image_review", ANAT_3T + "sub-002/fiducial/sub-002_ses-3Tanat_T2w_first-rigid.nii.gz"),
    ("image_review", ANAT_3T + "sub-003/fiducial/sub-003_ses-AOTanat_acq-3DTSEALL_T2w_fiducial-rigid.nii.gz"),
    ("image_review", ANAT_3T + "sub-003/fiducial/sub-003_ses-3Tanat_T1w_FS_fast_pve_0.nii.gz"),
    ("image_review", ANAT_3T + "sub-003/fiducial/sub-003_ses-3Tanat_T1w_FS_fast_pve_2.nii.gz"),
    ("image_review", FREESURFER + "sub-002/mri/orig/T2raw.mgz"),
    ("image_review", ANAT_3T + "sub-006/fiducial/sub-006_ses-3Tanat_T1w_FS.nii.gz"),
    ("image_review", ANAT_3T + "sub-006/fiducial/sub-006_ses-3Tanat_T1w2w.nii.gz"),
    ("image_review", ANAT_3T + "sub-006/fiducial/sub-006_ses-3Tanat_T2w_first-rigid_clip4096.nii.gz"),
    ("image_review", FREESURFER + "sub-006/mri/T1.mgz"),
    ("image_review", FREESURFER + "sub-006/mri/T12.nii.gz"),
    ("image_review", FREESURFER + "sub-006/mri/T2.prenorm.mgz"),
    ("image_review", FREESURFER + "sub-006/mri/orig_nu.mgz"),
    ("image_review", FREESURFER + "sub-006/mri/orig/001.mgz"),
    ("image_review", DERIVATIVES + "pycortex/db/sub-006/anatomicals/raw.nii.gz"),
    # names that do not exist yet
    ("image_review", ANAT_3T + "sub-006/fiducial/sub-006_ses-AOTanat_acq-ALL_part-mag_T1w_fiducial-rigid.nii.gz"),
    ("image_review", FREESURFER + "sub-006/mri/seghead.mgz"),
    ("image_review", FREESURFER + "sub-006/mri/T1.auto.mgz"),
    ("image_review", DERIVATIVES + "pycortex/db/sub-006/anatomicals/raw_2p0mm.nii.gz"),
    ("recording_review", MAIN + "rec-nordicstc_run-05_part-mag_bold.nii.gz"),
    ("recording_review", BIDS + "sub-003/ses-pRF1p6/func/sub-003_ses-pRF1p6_task-pRF_rec-nordic_run-01_part-mag_bold.nii.gz"),
    ("recording_review", MAIN + "run-05_eyetrack.edf"),
    ("recording_review", BIDS + "sub-002/ses-01/beh/sub-002_ses-01_task-memory_run-01_eyetrack.edf"),
    ("recording_review", MAIN + "run-05_scanphyslog.log"),
    ("recording_review", MAIN + "run-05_frames.pdf"),
    ("online_review", DERIVATIVES + "stimuli/annotations/0001_rv.mp4/behavior/online_behavior.yaml"),
    ("image_review", BIDS + "sub-002/ses-02/anat/sub-002_ses-02_acq-GRE_inplaneT2.nii.gz"),
])
def test_held_back_until_reviewed(packaged, point, path):
    rule = packaged.classify(path)
    assert rule.action == "publish" and point in rule.open
    assert packaged.open_points[point].blocks and not packaged.is_publishable(rule)


@pytest.mark.parametrize("path", [
    BIDS + "task-AOT_bold.json",
    BIDS + "sub-002/ses-AOTanat/anat/sub-002_ses-AOTanat_acq-GRE_inplaneT2.json",
    BIDS + "sub-003/ses-pRF1p6/func/sub-003_ses-pRF1p6_task-pRF_run-01_events.tsv",
    MAIN + "run-05_events.tsv",                                       # has paths, but is needed
    MAIN + "run-05_expsettings.yml",
    BIDS + "sub-001/ses-05/anat/sub-001_ses-05_acq-GRE_inplaneT2.nii.gz",
    BIDS + "sub-001/ses-05/fmap/sub-001_ses-05_acq-nordic_dir-AP_run-01_epi.nii.gz",
    ANAT_3T + "sub-005/fiducial/sub-005_ses-3Tanat_T1w_first-rigid.nii.gz",
    ANAT_3T + "sub-003/fiducial/sub-003_ses-3Tanat_T2w_first-rigid.nii.gz",
    ANAT_3T + "sub-003/fiducial/sub-003_ses-3Tanat_T1w_FS_fast_pve_1.nii.gz",
    ANAT_3T + "sub-006/fiducial/sub-006_ses-3Tanat_T2w_brain.nii.gz",
    ANAT_3T + "sub-006/fiducial/res-2p0mm/sub-006_ses-3Tanat_T1w_FS_T2BM_crop_resampled.nii.gz",
    ANAT_7T + "sub-006/T1/sub-006_ses-AOTanat_acq-mp2rageUP_space-3T_T1w.nii.gz",
    FREESURFER + "sub-005/mri/T1.mgz",
    FREESURFER + "sub-003/mri/orig/T2raw.mgz",
    FREESURFER + "sub-006/mri/brain.mgz",
    FREESURFER + "sub-006/mri/norm.mgz",
    FREESURFER + "sub-006/mri/brainmask.mgz",
    FREESURFER + "sub-006/mri/aseg.mgz",
    FREESURFER + "sub-006/mri/ribbon.mgz",
    FREESURFER + "sub-006/surf/lh.white",
    DERIVATIVES + "pycortex/db/sub-005/anatomicals/raw.nii.gz",
    DERIVATIVES + "aot_prep/sub-006/ses-01/anat/sub-006_ses-01_acq-GRE_inplaneT2_corrected.nii.gz",
    DERIVATIVES + "glmsingle/cifti/sub-001/ses-01/func/x_manifest.json",
    DERIVATIVES + "roi/group/cifti/atlas-wang_2015/group_space-fsLR170k_atlas-wang_2015_dlabel.nii",
    DERIVATIVES + "roi/sub-001/cifti/atlas-wang_2015/sub-001_space-fsLR_den-170k_atlas-wang_2015_dlabel.nii",
    DERIVATIVES + "stimuli/annotations/0001_rv.mp4/behavior_sdt/behavior_sdt.yaml",
    DERIVATIVES + "stimuli/annotations/0001_rv.mp4/behavior_sdt_confidence/behavior_sdt_confidence.yaml",
    DERIVATIVES + "stimuli/annotations/manifest/behavior_sdt_confidence.tsv",
    DERIVATIVES + "stimuli/annotations/manifest/behavior_sdt_confidence.yml",
    DERIVATIVES + "stimuli/annotations/manifest/online_behavior.tsv",  # one row per clip
])
def test_publishable_examples(packaged, path):
    assert packaged.is_publishable(packaged.classify(path))


def test_empty_phasediff_is_left_out(packaged):
    rule = packaged.classify(BIDS + "sub-001/ses-07/fmap/sub-001_ses-07_acq-nordic_run-01_part-mag_phasediff.nii.gz")
    assert (rule.action, rule.open) == ("exclude", ("empty_phasediff",))


@pytest.mark.parametrize("path", [
    "README.md",
    "sub-006/res-2p0mm/sub-006_ses-AOTanat_acq-mp2rageUP_space-3T_res-2p0mm_T1map.nii.gz",
    "sub-006/res-2p0mm/sub-006_ses-AOTanat_acq-mp2rageUP_space-3T_res-2p0mm_T1map.json",
    "sub-001/res-1p25mm/sub-001_ses-AOTanat_acq-MEGRE_space-3T_res-1p25mm_desc-veinsFraction_probseg.nii.gz",
    "sub-001/fsnative/sub-001_ses-AOTanat_acq-MEGRE_hemi-L_space-fsnative_desc-equivol10_Chimap.func.gii",
    "sub-001/fsnative/sub-001_ses-AOTanat_acq-MEGRE_hemi-L_space-fsnative_desc-equivol10_Chimap.json",
])
def test_resampled_7t_maps_have_a_rule(packaged, path):
    rule = packaged.classify(ANAT_7T + path)
    assert rule.id == "resampled" and packaged.is_publishable(rule)


#: Names that must never be published, wherever they are.
SECRETS = [
    "sub-001/scripts/recon-all.env", "sub-002/scripts/recon-all.env.bak", "sub-001/scripts/recon-all.log",
    "sub-001/scripts/deep/er/x.txt", "fsaverage/scripts/recon-all.env", "fsaverage/xhemi/scripts/recon-all.cmd",
    "scripts/x", "recon-all.env", "sub-001/mri/recon-all.env", "sub-001/surf/recon-all.env.bak2",
    "sub-001/stats/recon-all.env~", ".env", "sub-001/.env.local", "sub-001/label/environment.txt",
    "sub-001/mri/api_key.txt", "sub-001/mri/my-credentials.json", "group/id_rsa", "group/server.pem",
    "sub-001/mri/API_KEY.txt", "sub-001/mri/Scripts/recon.txt", "sub-001/mri/Recon-all.ENV",
]


def test_scripts_and_credentials_are_never_published(packaged, tmp_path):
    """Not even by a rule for everything that somebody puts first in every store."""
    data = yaml.safe_load(RULES_FILE.read_text())
    for store in data["stores"].values():
        store["rules"].insert(0, {"id": "everything", "publish": "**"})
    careless = tmp_path / "rules.yml"
    careless.write_text(yaml.safe_dump(data))
    careless = load_rules(careless)
    for store in packaged.stores:
        assert careless.match(store, "sub-001/any_file.nii.gz").id == "everything"
        for path in SECRETS:
            assert packaged.match(store, path).action == "exclude", (store, path)
            assert careless.match(store, path).action == "exclude", (store, path)


def test_other_rules_heed_the_case(packaged):
    assert packaged.classify(DERIVATIVES + "stimuli/rescaled_final/0001_RV.MP4") is None


def test_every_open_point_belongs_to_a_rule(packaged):
    used = {name for rules in packaged.stores.values() for rule in rules
            for name in rule.open}
    assert used == set(packaged.open_points)


def test_pruned_folders_hold_nothing_that_is_published(packaged):
    """An earlier publish rule inside a pruned folder would never be reached."""
    for store, rules in packaged.stores.items():
        for i, rule in enumerate(rules):
            if not rule.prune:
                continue
            for pattern in expand_braces(rule.pattern):
                assert pattern.endswith("/**"), rule.id
                inside = re.sub(r"\*\*/|\*", "x", pattern[:-3]).replace("?", "x") + "/\0"
                assert not [r.id for r in rules[:i] if r.action == "publish" and r.regex.match(inside)]


def test_command_and_rule_file_are_packaged():
    tomllib = pytest.importorskip("tomllib")      # Python 3.11
    with open(RULES_FILE.parents[2] / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)
    assert project["project"]["scripts"]["aot-release"] == "AOTaccess.release.cli:main"
    assert "AOTaccess.release" in project["tool"]["setuptools"]["packages"]
    assert project["tool"]["setuptools"]["package-data"] == {
        "AOTaccess": ["settings.yml"], "AOTaccess.release": [RULES_FILE.name]}      # no notebooks


# ---------------------------------------------------------------------------
# walking a dataset
# ---------------------------------------------------------------------------

@pytest.fixture
def dataset(tmp_path):
    """A small dataset: all store folders, some files in bids, and its rules."""
    root = tmp_path / "AOT"
    for store in _RELATIVE_LAYOUT.values():
        (root / store).mkdir(parents=True, exist_ok=True)
    for path, size in {
        "bids/aot/sub-001/a_bold.nii.gz": 10,
        "bids/aot/sub-002/b_bold.nii.gz": 20,
        "bids/aot/sub-002/head.nii.gz": 5,
        "bids/aot/sub-099/deep/inside/pilot.nii.gz": 1000,
        "temp/scratch.bin": 300,
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(b"0" * size)
    rules = load_rules(_write_rules(
        tmp_path,
        open_points={"review": {"for": "somebody", "blocks": True, "question": "Reviewed?"}},
        bids=[{"id": "pilots", "exclude": "sub-099/**", "prune": True, "why": "pilot"},
              {"id": "heads", "publish": "sub-*/head.nii.gz", "open": "review"},
              {"id": "bold", "publish": "sub-*/*_bold.nii.gz"}],
        dataset=[{"id": "temp", "exclude": "{temp,private}/**", "prune": True, "why": "scratch"}],
        global_rules=[{"id": "scripts", "exclude": "**/scripts/**", "why": "keys"}],
    ))
    return root, rules


def test_audit_counts_files_and_bytes(dataset):
    root, rules = dataset
    result = audit(root, rules)
    assert result.passed
    assert result.files == {("bids", "bold"): 2, ("bids", "heads"): 1}
    assert result.bytes[("bids", "bold")] == 30
    assert result.skipped == {("bids", "pilots"): 1, ("dataset", "temp"): 1}
    assert result.publishable == {"files": 2, "bytes": 30}


def test_audit_can_measure_what_is_excluded(dataset):
    root, rules = dataset
    result = audit(root, rules, prune=False)
    assert result.bytes[("bids", "pilots")] == 1000
    assert result.bytes[("dataset", "temp")] == 300
    assert not result.skipped


def test_audit_of_one_store_or_subject(dataset):
    root, rules = dataset
    result = audit(root, rules, stores=["bids"], subjects=[2])
    assert result.files == {("bids", "bold"): 1, ("bids", "heads"): 1}
    assert not result.skipped


def test_unclassified_file_and_folder_fail_the_audit(dataset):
    root, rules = dataset
    (root / "bids/aot/sub-001/surprise.txt").write_text("?")
    (root / "derivatives/new_store/deep").mkdir(parents=True)
    result = audit(root, rules)
    assert not result.passed
    assert sorted(result.unclassified) == ["bids/aot/sub-001/surprise.txt", "derivatives/new_store/"]


def test_links(dataset, tmp_path):
    root, rules = dataset
    folder = root / "bids/aot/sub-001"
    (folder / "linked_bold.nii.gz").symlink_to("a_bold.nii.gz")
    assert audit(root, rules).bytes[("bids", "bold")] == 40        # counted like a copy
    outside = tmp_path / "outside.nii.gz"
    outside.write_text("x")
    (folder / "far_bold.nii.gz").symlink_to(outside)
    (folder / "broken_bold.nii.gz").symlink_to("nowhere")
    result = audit(root, rules)
    assert result.problems == [("bad link", "bids/aot/sub-001/broken_bold.nii.gz"),
                               ("bad link", "bids/aot/sub-001/far_bold.nii.gz")]
    assert not result.passed


@pytest.mark.parametrize("target", [
    "private/T1.mgz",                                  # an excluded folder
    "bids/aot/sub-002/head.nii.gz",                    # held back
    "derivatives/roi/sub-001/scripts/recon-all.log",   # a rule for every store
    "derivatives/roi/unclassified.txt",
])
def test_links_to_files_that_stay_behind(dataset, target):
    """A copy of the link would publish its target under a harmless name."""
    root, rules = dataset
    (root / target).parent.mkdir(parents=True, exist_ok=True)
    (root / target).write_text("x")
    (root / "bids/aot/sub-001/linked_bold.nii.gz").symlink_to(root / target)
    result = audit(root, rules, stores=["bids"])
    assert result.problems == [("bad link", "bids/aot/sub-001/linked_bold.nii.gz")]
    assert result.files[("bids", "bold")] == 2


def test_a_link_that_is_not_published_may_point_anywhere(dataset):
    root, rules = dataset
    (root / "bids/aot/sub-001/head.nii.gz").symlink_to(root / "bids/aot/sub-002/head.nii.gz")
    assert audit(root, rules).passed


def test_empty_files_fail_the_audit(dataset):
    root, rules = dataset
    (root / "bids/aot/sub-001/empty_bold.nii.gz").write_text("")
    (root / "bids/aot/sub-099/deep/empty.txt").write_text("")         # not published anyway
    result = audit(root, rules, prune=False)
    assert result.problems == [("empty file", "bids/aot/sub-001/empty_bold.nii.gz")]
    assert not result.passed


def test_publishable_list(dataset, tmp_path):
    root, rules = dataset
    listing = tmp_path / "list.txt"
    audit(root, rules, publishable_list=listing)
    assert listing.read_text().splitlines() == [
        "bids/aot/sub-001/a_bold.nii.gz", "bids/aot/sub-002/b_bold.nii.gz"]


def test_no_list_if_the_audit_fails(dataset, tmp_path):
    root, rules = dataset
    (tmp_path / "list.txt").write_text("from an earlier audit")
    (root / "bids/aot/surprise.txt").write_text("?")
    audit(root, rules, publishable_list=tmp_path / "list.txt")
    assert not list(tmp_path.glob("list.txt*"))


def test_walk_writes_nothing(dataset):
    root, rules = dataset
    before = sorted(p.as_posix() for p in root.rglob("*"))
    list(walk(root, rules))
    assert sorted(p.as_posix() for p in root.rglob("*")) == before


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------

@pytest.fixture
def small_root(tmp_path):
    """A dataset with one clip, for the packaged rules."""
    for store in _RELATIVE_LAYOUT.values():
        (tmp_path / store).mkdir(parents=True, exist_ok=True)
    (tmp_path / _RELATIVE_LAYOUT["videos"] / "0001_fw.mp4").write_text("clip")
    return tmp_path


def test_command_passes_and_writes_the_list(small_root, capsys):
    listing = small_root.parent / f"{small_root.name}.txt"
    assert main(["audit", "--root", str(small_root), "--write-list", str(listing)]) == 0
    assert "Every file has a rule." in capsys.readouterr().out
    assert listing.read_text() == "derivatives/stimuli/rescaled_final/0001_fw.mp4\n"


def test_command_names_unclassified_files(small_root, capsys):
    (small_root / _RELATIVE_LAYOUT["videos"] / "notes.txt").write_text("?")
    assert main(["audit", "--root", str(small_root), "--store", "videos"]) == 1
    out = capsys.readouterr().out
    assert "1 unclassified" in out and "rescaled_final/notes.txt" in out


def test_command_reports_a_missing_dataset(tmp_path, capsys):
    assert main(["audit", "--root", str(tmp_path / "none")]) == 2
    assert "not found" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# the real dataset
# ---------------------------------------------------------------------------

@pytest.mark.cluster
def test_every_file_of_one_subject_has_a_rule(aot_config, packaged):
    """All stores, but of the subject folders only sub-001; `aot-release audit` does all."""
    result = audit(aot_config.path("dataset"), packaged, subjects=[1])
    assert not result.unclassified, (
        f"{len(result.unclassified)} files without a rule in {RULES_FILE}:\n"
        + "\n".join(result.unclassified[:20]))
    assert not result.problems
    assert result.files[("bids", "extra_runs")] > 0      # run-55 and run-66 of ses-05


@pytest.fixture(scope="module")
def clear_files(packaged):
    """``(store, rule id, path)`` of the publishable files of all anatomy and of sub-001."""
    root = Config().path("dataset")
    entries = list(walk(root, packaged, stores=["anatomy", "anatomy_7t", "freesurfer", "pycortex"]))
    entries += walk(root, packaged, stores=["bids", "preproced", "glmsingle", "transforms"], subjects=[1])
    return [(e.store, e.rule.id, e.path) for e in entries if packaged.is_publishable(e.rule)]


@pytest.mark.cluster
def test_no_scripts_or_environments_in_the_real_list(clear_files):
    clear = [path for store, _, path in clear_files if store == "freesurfer"]
    assert len(clear) > 1000
    assert not [path for path in clear if "/scripts/" in path or ".env" in path]


@pytest.mark.cluster
def test_gzip_headers_are_normalised(aot_config, clear_files):
    """No time (bytes 4 to 7) and no file name (bit 8 of byte 3)."""
    kinds = {}
    for store, rule, path in clear_files:
        # FreeSurfer's template is published as distributed
        if path.endswith((".gz", ".mgz")) and "/fsaverage/" not in path:
            kinds.setdefault((store, rule), []).append(path)
    assert len(kinds) > 15
    wrong = []
    for paths in kinds.values():
        for path in paths[::max(1, len(paths) // 20)]:       # some of every kind
            with open(aot_config.path("dataset") / path, "rb") as f:
                head = f.read(10)
            if head[4:8] != bytes(4) or head[3] & 8:
                wrong.append(path)
    assert not wrong


def _first_volume(path):
    """An image as ``(array, affine)``, without further volumes or colours."""
    image = nib.load(path)
    data = np.asarray(image.dataobj)
    return data.reshape(data.shape[:3] + (-1,))[..., 0], image.affine


def _reference_image(folders, sub):
    """The reference image of a subject, in the first folder that has one."""
    name = f"anat-3T/{sub}/fiducial/{sub}_ses-3Tanat_T1w_FS.nii.gz"
    found = [folder / name for folder in folders if (folder / name).exists()]
    assert found, f"no {name} in AOT_REFERENCE_IMAGES"
    return found[0]


def _face_points(root, reference, sub):
    """5000 points of the face in scanner coordinates (mm).

    They come from the reference image: the published one no longer shows them.
    """
    before, affine = _first_volume(reference)
    after, _ = _first_volume(root / DERIVATIVES / f"anat-3T/{sub}/fiducial/{sub}_ses-3Tanat_T1w_FS.nii.gz")
    points = nib.affines.apply_affine(
        affine, np.argwhere((before > 0.12 * np.median(before[before > 20])) & (after == 0)))
    return points[np.random.default_rng(0).choice(len(points), 5000, replace=False)]


def _share_of_face(path, points):
    """The share of ``points`` at which an image is not zero."""
    data, affine = _first_volume(path)
    at = np.rint(nib.affines.apply_affine(np.linalg.inv(affine), points)).astype(int)
    inside = ((at >= 0) & (at < data.shape)).all(axis=1)
    return np.count_nonzero(np.nan_to_num(data[tuple(at[inside].T)])) / len(points)


@pytest.mark.cluster
def test_published_heads_are_defaced(aot_config, clear_files):
    """The brain-only images are not tested: some contain a piece of the neck."""
    root = aot_config.path("dataset")
    if "AOT_REFERENCE_IMAGES" not in os.environ:
        pytest.skip("AOT_REFERENCE_IMAGES does not name the maintainers' reference images")
    folders = [Path(folder) for folder in os.environ["AOT_REFERENCE_IMAGES"].split(os.pathsep)]
    paths = [path for store, rule, path in clear_files
             if store in ("anatomy", "anatomy_7t", "freesurfer", "pycortex")
             and rule not in ("brain_images", "brain_volumes", "fsaverage")
             and path.endswith((".nii.gz", ".mgz"))]
    assert len(paths) > 300
    subjects = [f"sub-{s:03d}" for s in range(1, 9)]
    controls = [_reference_image(folders, sub) for sub in subjects]
    paths += controls
    with ProcessPoolExecutor(24) as pool:                     # 300 images of 512 x 512 x 512
        points = dict(zip(subjects, pool.map(_face_points, [root] * 8, controls, subjects)))
        shares = dict(zip(paths, pool.map(
            _share_of_face, [root / path for path in paths],
            [points[re.findall(r"sub-\d+", str(path))[-1]] for path in paths])))
    assert all(shares.pop(control) > 0.1 for control in controls)      # positive controls
    assert not {path: share for path, share in shares.items() if share > 0.05}


@pytest.mark.cluster
def test_roi_library_names_no_server_paths(aot_config, packaged):
    """Its files are not in the open point `internal_paths`."""
    root = aot_config.path("dataset")
    entries = walk(root, packaged, stores=["roi"], subjects=[1])
    texts = [e.path for e in entries if packaged.is_publishable(e.rule)
             and e.path.endswith((".json", ".tsv", ".yaml", ".md", "_dlabel.nii"))]
    assert len(texts) > 1000
    path = re.compile(rb"[\"' =:]/(net|research|home|scratch|tmp|data)/")
    assert path.search(b'"source": "/research/x"')                # positive control
    chosen = texts[::50] + [p for p in texts if "/sub-" not in p and "/group/mni" not in p]
    chosen += [p for p in texts if p.endswith("_dlabel.nii")]
    assert not [p for p in chosen if path.search((root / p).read_bytes())]


@pytest.mark.cluster
def test_excluded_phasediff_images_are_empty(aot_config, packaged):
    """If this fails they were made again: move them to `image_review`."""
    images = sorted((aot_config.path("bids") / "sub-001").glob("ses-*/fmap/*_acq-nordic_*_phasediff.nii.gz"))
    assert len(images) == 42
    assert not [f.name for f in images if np.any(nib.load(f).dataobj.get_unscaled())]

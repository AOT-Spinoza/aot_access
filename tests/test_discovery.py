"""Tests for the filesystem-backed discovery module."""

import pytest

from AOTaccess import discovery
from AOTaccess.config import Config


@pytest.mark.cluster
def test_subjects_returns_known_ids(aot_config):
    subs = discovery.subjects(config=aot_config)
    # All eight main-task subjects have GLMsingle outputs (sub-006 since
    # July 2026)
    assert subs == [1, 2, 3, 4, 5, 6, 7, 8]


@pytest.mark.cluster
def test_sessions_for_subject(aot_config):
    assert discovery.sessions(1, config=aot_config) == list(range(1, 13)) + ['fLocDur']


@pytest.mark.cluster
def test_runs_for_session(aot_config):
    assert discovery.runs(1, 1, config=aot_config) == list(range(1, 11))


@pytest.mark.cluster
def test_runs_of_all_sessions(aot_config):
    """Ten runs in each main session, also where BIDS holds aborted runs as well."""
    for sub in range(1, 9):
        for ses in list(range(1, 13)) + ["pRF"]:
            assert discovery.runs(sub, ses, config=aot_config) == list(range(1, 11)), (sub, ses)
        assert discovery.runs(sub, "fLocDur", config=aot_config) == [1, 2, 3, 4, 5], sub


@pytest.mark.cluster
def test_all_sources_of_runs_agree(aot_config):
    """The BIDS folder alone gives the runs that GLMsingle was given."""
    for sub in range(1, 9):
        for ses in range(1, 13):
            design = discovery._design_runs(aot_config, sub, ses)
            assert design == discovery._recorded_runs(aot_config, sub, ses), (sub, ses)


@pytest.mark.cluster
def test_videos_for_subject(aot_config):
    vids = discovery.videos(1, direction="fw", config=aot_config)
    assert len(vids) > 0
    # video ids are sorted ints in the 4-digit range
    assert all(isinstance(v, int) and 0 < v < 10_000 for v in vids)
    assert vids == sorted(vids)


@pytest.mark.cluster
def test_atlases_and_localizers(aot_config):
    assert "wang_2015" in discovery.atlases(config=aot_config)
    assert "prf" in discovery.localizers(config=aot_config)


def test_subjects_empty_when_store_absent(tmp_path):
    # No glmsingle/per_session dir under this root -> empty list
    assert discovery.subjects(config=Config(root_dir=tmp_path)) == []


@pytest.mark.parametrize("store", ["per_session", "cifti", "surface/fsnative_res-1p25mm"])
def test_subjects_and_sessions_of_a_copy_with_one_space(tmp_path, store):
    for name in ("sub-007/ses-03", "sub-007/ses-12", "sub-007/ses-fLocDur"):
        (tmp_path / "derivatives/glmsingle" / store / name).mkdir(parents=True)
    cfg = Config(root_dir=tmp_path)
    assert discovery.subjects(config=cfg) == [7]
    assert discovery.sessions(7, config=cfg) == [3, 12, "fLocDur"]


# ---------------------------------------------------------------------------
# runs() on a synthetic dataset
# ---------------------------------------------------------------------------

@pytest.fixture
def root(tmp_path):
    """sub-001 ses-05 with runs 1 and 2, and the aborted run 55 in BIDS."""
    design = tmp_path / "derivatives/glmsingle/per_session/design"
    preprocessed = tmp_path / "derivatives/aot_prep/sub-001/ses-05/func"
    raw = tmp_path / "bids/aot/sub-001/ses-05/func"
    for folder in (design, preprocessed, raw):
        folder.mkdir(parents=True)
    for run in ("01", "02"):
        (design / f"design_sub_01_ses_05_run_{run}.npy").touch()
        (preprocessed / f"sub-001_ses-05_task-AOT_run-{run}_bold.nii.gz").touch()
        (raw / f"sub-001_ses-05_task-AOT_run-{run}_expsettings.yml").touch()
    for run in ("01", "02", "55"):
        (raw / f"sub-001_ses-05_task-AOT_run-{run}_events.tsv").touch()
        (raw / f"sub-001_ses-05_task-AOT_rec-nordic_run-{run}_part-mag_bold.nii.gz").touch()
    # files of another subject and session
    (design / "design_sub_02_ses_05_run_03.npy").touch()
    (design / "design_sub_01_ses_06_run_04.npy").touch()
    return tmp_path


def _empty(folder):
    for path in folder.iterdir():
        path.unlink()


def test_runs_come_from_the_design_files(root):
    _empty(root / "derivatives/aot_prep/sub-001/ses-05/func")
    _empty(root / "bids/aot/sub-001/ses-05/func")
    assert discovery.runs(1, 5, config=Config(root_dir=root)) == [1, 2]
    assert discovery.runs("sub-001", "05", config=Config(root_dir=root)) == [1, 2]
    assert discovery.runs(2, 5, config=Config(root_dir=root)) == [3]


def test_runs_without_design_files(root):
    _empty(root / "derivatives/glmsingle/per_session/design")
    assert discovery.runs(1, 5, config=Config(root_dir=root)) == [1, 2]     # preprocessed BOLD
    _empty(root / "derivatives/aot_prep/sub-001/ses-05/func")
    assert discovery.runs(1, 5, config=Config(root_dir=root)) == [1, 2]     # BIDS, without run 55


def test_runs_of_an_unknown_session(root):
    assert discovery.runs(1, 9, config=Config(root_dir=root)) == []

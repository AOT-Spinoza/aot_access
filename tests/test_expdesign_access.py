"""ExpDesignAccess (movie order from events.tsv) and the raw run files beside it."""

import nibabel as nib
import numpy as np
import pytest

from AOTaccess.bids_access import BidsAccess
from AOTaccess.errors import DataNotFoundError
from AOTaccess.expdesign_access import ExpDesignAccess
from AOTaccess.explog_access import ExpLogAccess

RUNS = {
    1: ["0007_fw", "blank", "0012_rv"],
    2: ["0007_rv", "0012_rv"],
}


def _events(movies):
    lines = ["trial_nr\tonset\tevent_type\tmovie_file", "0\t0.0\tstim\t"]
    for i, movie in enumerate(movies):
        name = "blank" if movie == "blank" else f"/experiments/videos/{movie}.mp4"
        lines += [f"{i + 2}\t{4 * i}.0\tfix_pre\t{name}", f"{i + 2}\t{4 * i + 1}.0\tmovie\t{name}"]
    return "\n".join(lines) + "\n"


@pytest.fixture
def dataset(tmp_path):
    func = tmp_path / "bids/aot/sub-001/ses-01/func"
    func.mkdir(parents=True)
    for run, movies in RUNS.items():
        (func / f"sub-001_ses-01_task-AOT_run-{run:02d}_events.tsv").write_text(_events(movies))
        # a finished run has its settings file next to it
        (func / f"sub-001_ses-01_task-AOT_run-{run:02d}_expsettings.yml").touch()
    return tmp_path


def test_movies_come_in_order_of_presentation_with_blanks(dataset):
    design = ExpDesignAccess(root_dir=dataset)
    assert design.read_session_expdesign(1, 1) == [
        ["0007_fw.mp4", "blank", "0012_rv.mp4"], ["0007_rv.mp4", "0012_rv.mp4"],
    ]
    assert design.read_expdesign_file(1, 1, 2) == {
        "stimuli": {"movie_files": ["0007_rv.mp4", "0012_rv.mp4"]}
    }


def test_session_lists_drop_blanks_and_merge_directions(dataset, capsys):
    design = ExpDesignAccess(root_dir=dataset)
    assert design.append_all_trials_without_blanks(1, 1) == [
        "0007_fw.mp4", "0012_rv.mp4", "0007_rv.mp4", "0012_rv.mp4",
    ]
    assert design.get_session_video_indexes(1, 1) == ["0007", "0012", "0007", "0012"]
    assert design.get_session_uniqe_video_indexes("sub-001", 1) == ["0007", "0012"]
    assert capsys.readouterr().out == ""


def test_an_unknown_movie_name_is_an_error_not_a_gap(dataset):
    events = dataset / "bids/aot/sub-001/ses-01/func/sub-001_ses-01_task-AOT_run-02_events.tsv"
    events.write_text(_events(["0007_rv", "practice"]))
    with pytest.raises(ValueError, match="practice"):
        ExpDesignAccess(root_dir=dataset).append_all_trials_without_blanks(1, 1)


def test_missing_events_name_the_path(dataset):
    design = ExpDesignAccess(root_dir=dataset)
    with pytest.raises(DataNotFoundError, match="run-09_events.tsv"):
        design.run_movies(1, 1, 9)
    with pytest.raises(DataNotFoundError, match="ses-05"):
        design.get_session_video_indexes(1, 5)


def test_run_logs(dataset):
    func = dataset / "bids/aot/sub-001/ses-01/func"
    logs = ExpLogAccess(root_dir=dataset)
    with pytest.raises(DataNotFoundError, match="task-AOT_run-01_eyetrack.edf"):
        logs.get_eyetrack_edf(1, 1, 1)
    (func / "sub-001_ses-01_task-AOT_run-01_eyetrack.edf").touch()
    assert logs.get_eyetrack_edf(1, 1, 1).name.endswith("run-01_eyetrack.edf")

    with pytest.raises(DataNotFoundError, match="scanphyslog.log"):
        logs.read_scanphyslog_log(1, 1, 1)
    (func / "sub-001_ses-01_task-AOT_run-01_scanphyslog.log").write_text("one")
    (func / "sub-001_ses-01_task-aot_run-02_scanphyslog.log").write_text("two")
    assert [logs.read_scanphyslog_log(1, 1, run) for run in (1, 2)] == ["one", "two"]


def test_reference_images_with_and_without_a_direction(dataset):
    func = dataset / "bids/aot/sub-001/ses-01/func"
    for i, name in enumerate(["part-mag", "dir-PA_part-mag"]):
        image = nib.Nifti1Image(np.full((2, 2, 2), i, dtype=np.uint8), np.eye(4))
        nib.save(image, func / f"sub-001_ses-01_{name}_sbref.nii.gz")
    bids = BidsAccess(root_dir=dataset)
    assert bids.read_sbref(1, 1).get_fdata().max() == 0
    assert bids.read_sbref(1, 1, dir="PA").get_fdata().max() == 1
    with pytest.raises(DataNotFoundError, match="dir-AP_part-mag_sbref"):
        bids.read_sbref(1, 1, dir="AP")
    (func / "sub-001_ses-01_part-mag_sbref.nii.gz").unlink()
    with pytest.raises(DataNotFoundError, match="pass dir='AP' or dir='PA'"):
        bids.read_sbref(1, 1)


@pytest.mark.parametrize("read", [
    lambda b: b.read_events_tsv(1, 1, 9),
    lambda b: b.read_bold(1, 1, 1),
    lambda b: b.read_inplane_T2(1, 1),
    lambda b: b.read_memory_events(1, 1),
    lambda b: b.read_output_csv(1, 1, 1),
    lambda b: b.read_fmap_file(1, 1, "nordic", "AP", 1),
    lambda b: b.read_phasediff(1, 1, 1),
    lambda b: b.read_global_json("dataset_description.json"),
    lambda b: b.read_acq_json("MEGRE"),
])
def test_missing_raw_files_raise_data_not_found(dataset, read):
    with pytest.raises(DataNotFoundError, match=str(dataset)):
        read(BidsAccess(root_dir=dataset))


@pytest.mark.cluster
def test_real_raw_files_are_found(aot_config):
    bids, logs = BidsAccess(config=aot_config), ExpLogAccess(config=aot_config)
    assert bids.read_sbref(6, 5, dir="AP").shape == bids.read_sbref(6, 5, dir="PA").shape
    assert bids.read_inplane_T2(6, 5).ndim == 3
    assert bids.read_fmap_file(6, 5, "nordic", "AP", 1).ndim in (3, 4)
    assert bids.read_phasediff(6, 5, 1).ndim in (3, 4)
    assert logs.get_eyetrack_edf(6, 5, 1).stat().st_size > 1e6
    assert len(logs.read_scanphyslog_log(6, 5, 1)) > 1e6             # stored as task-aot
    assert len(logs.read_scanphyslog_log(1, 1, 1)) > 1e6             # stored as task-AOT


@pytest.mark.cluster
@pytest.mark.parametrize("sub, ses", [(1, 1), (6, 9)])
def test_real_session_matches_the_trial_table(aot_config, sub, ses):
    from AOTaccess.subject import AOTSubject

    design = ExpDesignAccess(config=aot_config)
    movies = design.append_all_trials_without_blanks(sub, ses)
    assert len(movies) == 720
    assert len(design.get_session_uniqe_video_indexes(sub, ses)) == 180
    trials = AOTSubject(sub, config=aot_config).trial_info(ses=ses)
    trials = trials[~trials.is_blank]
    assert movies == [f"{int(t.video):04d}_{t.direction}.mp4" for t in trials.itertuples()]

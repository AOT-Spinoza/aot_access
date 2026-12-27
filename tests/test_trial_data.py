"""build_trial_data: trials joined with gaze, the memory task and online behaviour."""

import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

from AOTaccess.subject import AOTSubject
from AOTaccess.trial_data import (
    GAZE_COLUMNS, MEMORY_COLUMNS, ONLINE_CLIP_COLUMNS, ONLINE_VIDEO_COLUMNS,
    ONLINE_VIDEO_CONF_COLUMNS, build_trial_data,
)

ADDED = [*GAZE_COLUMNS, *MEMORY_COLUMNS, *ONLINE_CLIP_COLUMNS, *ONLINE_VIDEO_COLUMNS,
         *ONLINE_VIDEO_CONF_COLUMNS]
# Two runs of session 1; run 2 has no eye tracking
MOVIES = {1: ["0007_fw", "blank", "0012_rv"], 2: ["0012_fw", "0007_fw"]}
ANNOTATIONS = "derivatives/stimuli/annotations"


@pytest.fixture
def root(tmp_path):
    session = tmp_path / "bids/aot/sub-001/ses-01"
    (session / "func").mkdir(parents=True)
    (session / "beh").mkdir()
    (tmp_path / "derivatives/glmsingle/per_session/sub-001/ses-01").mkdir(parents=True)
    for run, movies in MOVIES.items():
        rows = ["trial_nr\tevent_type\tmovie_file"]
        rows += [f"{i + 2}\tmovie\t" + (m if m == "blank" else f"/x/{m}.mp4")
                 for i, m in enumerate(movies)]
        stem = session / f"func/sub-001_ses-01_task-AOT_run-{run:02d}"
        stem.with_name(stem.name + "_events.tsv").write_text("\n".join(rows) + "\n")
        stem.with_name(stem.name + "_expsettings.yml").touch()       # marks a finished run

    # video 7 was tested and missed, 12 was not tested, 30 is a lure
    (session / "beh/sub-001_ses-01_task-memory_run-01_events.tsv").write_text(
        "trial_nr\tonset\tevent_type\tresponse\tpicture_file\n"
        "2\t1.0\tpicture\t\t/x/0007_fw.png\n2\t1.5\tresponse\tk\t/x/0007_fw.png\n"
        "3\t2.0\tpicture\t\t/x/0030_fw.png\n3\t2.4\tresponse\tj\t/x/0030_fw.png\n")

    eye = tmp_path / "derivatives/eyetracking"
    eye.mkdir(parents=True)
    index = pd.DataFrame([
        {"sub": sub, "ses": 1, "run": 1, "trial_nr": i + 2, "trial": i,
         "video": np.nan if m == "blank" else int(m[:4]),
         "direction": np.nan if m == "blank" else m[5:],
         "n_samples": 2500, "valid_frac": 0.1 * (i + 1), "n_blinks": 10 * i,
         "median_x_deg": sub + i, "median_y_deg": -i, "dispersion_deg": 0.2, "median_pupil": 1000.0}
        for sub in (1, 2) for i, m in enumerate(MOVIES[1])
    ])
    index.to_csv(eye / "trials.tsv", sep="\t", index=False)
    pd.DataFrame({"sub": [1, 2], "ses": 1, "run": 1, "included": [False, True]}).to_csv(
        eye / "qc_runs.tsv", sep="\t", index=False)

    notes = tmp_path / ANNOTATIONS
    (notes / "manifest").mkdir(parents=True)
    pd.DataFrame({
        "source_id": [7, 7, 12, 12], "direction": ["forward", "backward"] * 2,
        "direction_accuracy_raw": [0.9, 0.2, 0.7, 0.6], "mean_confidence": [4.0, 3.0, 2.0, 1.0],
        "mean_direction_rt_ms": [900, 800, 700, 600],
    }).to_csv(notes / "manifest/online_behavior.tsv", sep="\t", index=False)
    for video, dprime in ((7, 1.25), (12, -0.5)):
        folder = notes / f"{video:04d}_fw.mp4/behavior_sdt"
        folder.mkdir(parents=True)
        (folder / "behavior_sdt.yaml").write_text(
            yaml.safe_dump({"source": {"dprime": dprime, "c": dprime / 10}}))
        folder = notes / f"{video:04d}_fw.mp4/behavior_sdt_confidence"
        folder.mkdir()
        (folder / "behavior_sdt_confidence.yaml").write_text(
            yaml.safe_dump({"source": {"dprime_conf": dprime + 10, "c_conf": dprime + 20}}))
    return tmp_path


def _subject(root):
    from AOTaccess.config import Config
    return AOTSubject(1, config=Config(root_dir=root))


def test_every_trial_keeps_its_row_and_gets_its_own_values(root):
    subject = _subject(root)
    before = subject.trial_table().copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = subject.trial_data()
    pd.testing.assert_frame_equal(t[before.columns], before)
    pd.testing.assert_frame_equal(subject.trial_table(), before)         # the cached table is untouched
    assert list(t.columns) == [*before.columns, *ADDED]

    # rows: 7 fw, blank, 12 rv | 12 fw, 7 fw
    assert t.gaze_valid_frac[:3].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert t.gaze_median_x_deg[:3].tolist() == [1, 2, 3]                 # subject 1, not 2
    assert t.gaze_blink_samples[:3].tolist() == [0, 10, 20]
    assert t.gaze_included[:3].tolist() == [False, False, False]
    assert t.loc[3:, GAZE_COLUMNS].isna().all(axis=None)                 # run without eye tracking

    assert t.mem_tested.fillna(False).tolist() == [True, False, False, False, True]
    assert t.mem_tested.isna().tolist() == [False, True, False, False, False]
    assert t.mem_correct[[0, 4]].tolist() == [False, False]
    assert t.mem_correct[[1, 2, 3]].isna().all()
    assert t.mem_rt[[0, 4]].tolist() == pytest.approx([0.5, 0.5])

    assert t.online_accuracy[[0, 2, 3, 4]].tolist() == [0.9, 0.6, 0.7, 0.9]
    assert t.online_confidence[[0, 2, 3, 4]].tolist() == [4, 1, 2, 4]
    assert t.online_rt[[0, 2, 3, 4]].tolist() == pytest.approx([0.9, 0.6, 0.7, 0.9])
    assert t.online_dprime[[0, 2, 3, 4]].tolist() == [1.25, -0.5, -0.5, 1.25]
    assert t.online_criterion[[0, 2]].tolist() == pytest.approx([0.125, -0.05])
    assert t.online_dprime_conf[[0, 2, 3, 4]].tolist() == [11.25, 9.5, 9.5, 11.25]
    assert t.online_criterion_conf[[0, 2]].tolist() == [21.25, 19.5]
    assert list(t.columns[-3:]) == ["online_criterion", "online_dprime_conf", "online_criterion_conf"]
    assert t.loc[1, ADDED[len(GAZE_COLUMNS):]].isna().all()


def test_sources_can_be_left_out(root):
    subject = _subject(root)
    plain = list(subject.trial_table().columns)
    assert list(build_trial_data(subject, gaze=False, behavior=False).columns) == plain
    assert list(build_trial_data(subject, behavior=False).columns) == [*plain, *GAZE_COLUMNS]
    assert list(build_trial_data(subject, gaze=False).columns) == [*plain, *ADDED[len(GAZE_COLUMNS):]]


def test_the_condensed_dprime_table_is_preferred(root):
    (root / ANNOTATIONS / "manifest/behavior_sdt.tsv").write_text("source_id\tdprime\tc\n7\t3.0\t0.5\n")
    t = _subject(root).trial_data(gaze=False)
    assert t.online_dprime[[0, 4]].tolist() == [3.0, 3.0]
    assert t.online_dprime[[2, 3]].isna().all()                          # not in the table
    assert t.online_dprime_conf[[0, 2]].tolist() == [11.25, 9.5]         # this one still has no table


def test_the_condensed_confidence_table_is_preferred(root):
    (root / ANNOTATIONS / "manifest/behavior_sdt_confidence.tsv").write_text(
        "source_id\tevidence_fw\tdprime_conf\tc_conf\n0007\t9.0\t3.0\t0.5\n")
    t = _subject(root).trial_data(gaze=False)
    assert t.online_dprime_conf[[0, 4]].tolist() == [3.0, 3.0]
    assert t.online_criterion_conf[[0, 4]].tolist() == [0.5, 0.5]
    assert t.online_dprime_conf[[2, 3]].isna().all()
    assert t.online_dprime[[0, 2]].tolist() == [1.25, -0.5]              # the standard values are as before


def test_without_the_confidence_files_only_their_columns_are_empty(root):
    paths = list((root / ANNOTATIONS).glob("*/behavior_sdt_confidence/behavior_sdt_confidence.yaml"))
    assert len(paths) == 2
    for path in paths:
        path.rename(path.with_suffix(".away"))
    with pytest.warns(UserWarning) as caught:
        t = _subject(root).trial_data()
    for path in paths:                                       # files that arrive later are found
        path.with_suffix(".away").rename(path)
    complete = _subject(root).trial_data()
    assert len(caught) == 1 and caught[0].filename == __file__
    for part in ("online_dprime_conf", "online_criterion_conf", "behavior_sdt_confidence.yaml"):
        assert part in str(caught[0].message)
    assert t[list(ONLINE_VIDEO_CONF_COLUMNS)].isna().all(axis=None)
    assert complete.online_dprime_conf[0] == 11.25
    others = [c for c in complete.columns if c not in ONLINE_VIDEO_CONF_COLUMNS]
    pd.testing.assert_frame_equal(t[others], complete[others])
    assert list(t.columns) == list(complete.columns)


def test_a_missing_confidence_file_empties_only_its_own_video(root):
    (root / ANNOTATIONS / "0012_fw.mp4/behavior_sdt_confidence/behavior_sdt_confidence.yaml").unlink()
    t = _subject(root).trial_data(gaze=False)
    assert t.online_dprime_conf[[0, 4]].tolist() == [11.25, 11.25]
    assert t.online_dprime_conf[[2, 3]].isna().all()
    assert t.online_dprime[[0, 2]].tolist() == [1.25, -0.5]


def test_absent_sources_leave_empty_columns_and_warn_once_each(root):
    (root / "derivatives/eyetracking/trials.tsv").unlink()
    (root / "bids/aot/sub-001/ses-01/beh/sub-001_ses-01_task-memory_run-01_events.tsv").unlink()
    (root / ANNOTATIONS / "manifest/online_behavior.tsv").unlink()
    for path in (root / ANNOTATIONS).glob("*/behavior_sdt*/behavior_sdt*.yaml"):
        path.unlink()
    subject = _subject(root)
    with pytest.warns(UserWarning) as caught:
        t = subject.trial_data()
    messages = [str(w.message) for w in caught]
    assert len(messages) == 5
    for part in ("trials.tsv", "task-memory", "online_behavior.tsv", "behavior_sdt.yaml",
                 "behavior_sdt_confidence.yaml"):
        assert sum(part in m for m in messages) == 1
    assert all(w.filename == __file__ for w in caught)                   # points at the caller
    assert len(t) == 5
    assert t[ADDED].isna().all(axis=None)


def test_a_repeated_key_is_an_error_not_an_extra_row(root):
    path = root / "derivatives/eyetracking/trials.tsv"
    index = pd.read_csv(path, sep="\t")
    pd.concat([index, index.iloc[:1]]).to_csv(path, sep="\t", index=False)
    with pytest.raises(pd.errors.MergeError):
        _subject(root).trial_data(behavior=False)


def test_gaze_of_another_clip_is_an_error(root):
    path = root / "derivatives/eyetracking/trials.tsv"
    index = pd.read_csv(path, sep="\t")
    index.loc[2, "video"] = 13
    index.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="trial_nr=4"):
        _subject(root).trial_data(behavior=False)


# ---------------------------------------------------------------------------
# real data
# ---------------------------------------------------------------------------
@pytest.mark.cluster
@pytest.mark.parametrize("sub", range(1, 9))
def test_real_joins_hit_the_right_trials(aot_config, sub):
    subject = AOTSubject(sub, config=aot_config)
    trials = subject.trial_table()
    t = subject.trial_data()
    pd.testing.assert_frame_equal(t[trials.columns], trials)
    assert len(t) == 12 * 10 * 84

    # Row by row, over all sessions: the clip and its repetition in both tables.
    eye = subject.eyetracking.read_trial_index()
    eye = eye[eye["sub"] == sub].set_index(["ses", "run", "trial_nr"])
    lost = (t.ses == 9) & (t.run == 2) if sub == 6 else pd.Series(False, index=t.index)
    assert t.gaze_n_samples.isna().equals(lost)
    kept = t[~lost]
    same = eye.loc[pd.MultiIndex.from_frame(kept[["ses", "run", "trial_nr"]])]
    for column in ("video", "direction", "rep", "is_blank", "trial"):
        mine, theirs = kept[column].reset_index(drop=True), same[column].reset_index(drop=True)
        assert ((mine == theirs) | (mine.isna() & theirs.isna())).all(), column
    assert np.allclose(kept.gaze_median_x_deg, same.median_x_deg, equal_nan=True)

    qc = subject.eyetracking.read_qc().set_index(["sub", "ses", "run"]).included
    for (ses, run), rows in kept.groupby(["ses", "run"]):
        assert (rows.gaze_included == qc[sub, ses, run]).all()

    shown = t[~t.is_blank]
    short = {1: range(1, 11), 2: range(1, 7)}.get(sub, ())
    tested = shown.groupby("ses").mem_tested.mean()
    assert all(tested[ses] == (0.5 if ses in short else 1.0) for ses in range(1, 13))
    assert (shown.groupby(["ses", "video"]).mem_correct.nunique() <= 1).all()
    assert shown.loc[shown.mem_tested, ["mem_correct", "mem_rt"]].notna().all(axis=None)
    online = [*ONLINE_CLIP_COLUMNS, *ONLINE_VIDEO_COLUMNS, *ONLINE_VIDEO_CONF_COLUMNS]
    assert shown[online].notna().all(axis=None)
    assert t.loc[t.is_blank, ADDED[len(GAZE_COLUMNS):]].isna().all(axis=None)


@pytest.mark.cluster
def test_real_values_equal_what_the_single_readers_return(aot_config):
    from AOTaccess.memoryscore_access import MemoryScoreAccess
    from AOTaccess.stimulus_info_access import StimuliInfoAccess

    subject = AOTSubject(3, config=aot_config)
    t = subject.trial_data()
    rows = t[~t.is_blank & (t.ses == 4) & (t.run == 3)].iloc[[0, 20, 50]]
    stimuli = StimuliInfoAccess(config=aot_config)
    answers = MemoryScoreAccess(config=aot_config).read_memory_trials(3, 4).set_index("video")
    for row in rows.itertuples():
        gaze = subject.get_trial_gaze(4, 3, row.trial)
        assert len(gaze) == row.gaze_n_samples
        assert gaze.valid.mean() == pytest.approx(row.gaze_valid_frac, abs=1e-4)
        assert gaze.x[gaze.valid == 1].median() == pytest.approx(row.gaze_median_x_deg, abs=1e-4)
        assert gaze.blink.sum() == row.gaze_blink_samples
        assert answers.loc[row.video, "correct"] == row.mem_correct
        assert answers.loc[row.video, "rt"] == pytest.approx(row.mem_rt)
        clip = stimuli.read_online_behavior_table(int(row.video), row.direction).iloc[0]
        assert clip.direction_accuracy_raw == row.online_accuracy
        detail = stimuli.read_video_behavior_sdt(int(row.video), row.direction)["source"]
        assert (detail["dprime"], detail["c"]) == (row.online_dprime, row.online_criterion)
        detail = stimuli.read_video_behavior_sdt_confidence(int(row.video), row.direction)["source"]
        assert (detail["dprime_conf"], detail["c_conf"]) == (row.online_dprime_conf, row.online_criterion_conf)


@pytest.mark.cluster
def test_real_confidence_columns_without_the_table(aot_config, monkeypatch):
    """The files of the videos give the same as the table, and nothing is reported absent."""
    from AOTaccess.errors import DataNotFoundError
    from AOTaccess.stimulus_info_access import StimuliInfoAccess

    subject = AOTSubject(3, config=aot_config)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_table = subject.trial_data(gaze=False)

        def absent(self, video=None):
            raise DataNotFoundError("no table")
        monkeypatch.setattr(StimuliInfoAccess, "read_behavior_sdt_confidence_table", absent)
        from_files = subject.trial_data(gaze=False)
    pd.testing.assert_frame_equal(from_table, from_files)

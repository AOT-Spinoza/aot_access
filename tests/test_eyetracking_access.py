"""Eye-tracking access: synthetic derivative fixture plus a cluster smoke test."""

import json

import h5py
import numpy as np
import pandas as pd
import pytest

from AOTaccess.eyetracking_access import EyetrackingAccess
from AOTaccess.errors import DataNotFoundError

SFREQ = 1000.0
TRIAL_SECONDS = 3.6


def _stem(sub, ses, run):
    return f"sub-{sub:03d}_ses-{ses:02d}_task-AOT_run-{run:02d}"


def _write_run(root, sub, ses, run, trials):
    folder = root / "derivatives" / "eyetracking" / f"sub-{sub:03d}" / f"ses-{ses:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    stem = _stem(sub, ses, run)
    # one sample per millisecond across the requested trials, phase-structured
    t_el, trial_nr, phase = [], [], []
    for trial in trials:
        onset = trial["onset_fix_pre_el"]
        for offset, phase_id, duration in ((0.0, 0, 0.1), (0.1, 1, 2.5), (2.6, 2, 0.1)):
            samples = int(round(duration * SFREQ))
            t_el.extend(onset + offset + np.arange(samples) / SFREQ)
            trial_nr.extend([trial["trial_nr"]] * samples)
            phase.extend([phase_id] * samples)
    t_el = np.asarray(t_el)
    phase = np.asarray(phase, dtype=np.int8)
    trial_nr = np.asarray(trial_nr, dtype=np.int16)
    samples = {
        "t_el": t_el,
        "t_exp": t_el + 0.005,
        "t_scan": t_el,
        "x_px": 960.0 + 4.0 * np.sin(t_el),
        "y_px": 540.0 + 2.0 * np.cos(t_el),
        "x_deg": 0.25 * np.sin(t_el),
        "y_deg": 0.15 * np.cos(t_el),
        "u_video": np.full(len(t_el), 0.5),
        "v_video": np.full(len(t_el), 0.5),
        "pupil_raw": np.full(len(t_el), 1700.0),
        "pupil_interp": np.full(len(t_el), 1700.0),
        "pupil_bp": np.zeros(len(t_el)),
        "valid": np.ones(len(t_el), dtype=np.uint8),
        "blink": np.zeros(len(t_el), dtype=np.uint8),
        "saccade": np.zeros(len(t_el), dtype=np.uint8),
        "trial_nr": trial_nr,
        "phase": phase,
        "frame": np.where(phase == 1, ((t_el % 2.5) * 24).astype(np.int8), -1).astype(np.int8),
    }
    with h5py.File(folder / f"{stem}_desc-samples_eyetrack.h5", "w") as handle:
        group = handle.create_group("samples")
        for name, values in samples.items():
            values = np.atleast_1d(values)
            group.create_dataset(name, data=values, compression="gzip")
    pd.DataFrame({"kind": ["blink"], "eye": ["L"], "start_el": [1.0], "end_el": [1.1],
                  "duration_s": [0.1]}).to_csv(
        folder / f"{stem}_desc-events_eyetrack.tsv", sep="\t", index=False)
    (folder / f"{stem}_desc-qc_eyetrack.json").write_text(json.dumps({"included": True}))
    return samples


@pytest.fixture
def derivative(tmp_path):
    root = tmp_path / "dataset"
    trials = [
        {"trial_nr": 2, "onset_fix_pre_el": 10.0},
        {"trial_nr": 3, "onset_fix_pre_el": 13.6},
    ]
    rows = []
    for trial in trials:
        rows.append({
            "sub": 3, "ses": 4, "run": 3, "task": "AOT", "trial": trial["trial_nr"] - 2,
            "trial_nr": trial["trial_nr"], "video": 649 if trial["trial_nr"] == 2 else 671,
            "direction": "fw", "rep": 0 if trial["trial_nr"] == 2 else 1,
            "is_blank": False,
            "onset_fix_pre_el": trial["onset_fix_pre_el"],
            "onset_movie_el": trial["onset_fix_pre_el"] + 0.1,
            "onset_fix_post_el": trial["onset_fix_pre_el"] + 2.6,
            "onset_movie_exp": trial["onset_fix_pre_el"] + 0.105,
            "n_samples": 2500, "valid_frac": 1.0,
        })
    _write_run(root, 3, 4, 3, trials)
    eyetrack = root / "derivatives" / "eyetracking"
    pd.DataFrame(rows).to_csv(eyetrack / "trials.tsv", sep="\t", index=False)
    pd.DataFrame([{"sub": 3, "ses": 4, "run": 3, "included": True}]).to_csv(
        eyetrack / "qc_runs.tsv", sep="\t", index=False)
    return root


def test_reads_trial_gaze_relative_to_the_movie_onset(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    gaze = eye.read_trial_gaze(3, 4, 3, 0, phase="movie")
    assert list(gaze.columns) == ["t", "x", "y", "pupil_interp", "valid", "blink", "saccade", "frame"]
    assert gaze.t.min() == pytest.approx(0.0, abs=1e-6)
    assert gaze.t.max() == pytest.approx(2.5, abs=1e-3)
    assert len(gaze) == 2500
    assert gaze.frame.max() == 59


def test_trial_is_the_zero_based_movie_index_and_trial_nr_is_available_by_keyword(derivative):
    """The default `trial` matches AOTSubject.trial_table, not the raw events trial_nr."""
    eye = EyetrackingAccess(root_dir=derivative)
    by_trial = eye.read_trial_gaze(3, 4, 3, 0, columns=("t", "x", "y"))
    by_number = eye.read_trial_gaze(3, 4, 3, 2, columns=("t", "x", "y"), by="trial_nr")
    pd.testing.assert_frame_equal(by_trial, by_number)
    with pytest.raises(DataNotFoundError):
        eye.read_trial_gaze(3, 4, 3, 2)          # trial index 2 does not exist
    with pytest.raises(ValueError):
        eye.read_trial_gaze(3, 4, 3, 0, by="nonsense")


def test_units_change_the_returned_columns(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    px = eye.read_trial_gaze(3, 4, 3, 0, units="px", columns=("t", "x", "y"))
    deg = eye.read_trial_gaze(3, 4, 3, 0, units="deg", columns=("t", "x", "y"))
    assert abs(px.x.mean() - 960.0) < 10 and abs(deg.x.mean()) < 1
    with pytest.raises(ValueError):
        eye.read_trial_gaze(3, 4, 3, 0, units="furlongs")


def test_padding_extends_the_window(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    padded = eye.read_trial_gaze(3, 4, 3, 0, pad=(0.1, 0.1), columns=("t",))
    assert padded.t.min() == pytest.approx(-0.1, abs=1e-3)
    assert padded.t.max() == pytest.approx(2.6, abs=1e-3)


def test_discovery_and_per_run_tables(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    assert eye.available()
    assert eye.sessions(3) == [4]
    assert eye.runs(3, 4) == [3]
    assert list(eye.trials(3, 4, 3).trial_nr) == [2, 3]
    assert len(eye.read_run_events(3, 4, 3, kind="blink")) == 1
    assert eye.read_run_qc(3, 4, 3)["included"] is True
    assert bool(eye.read_qc().included.iloc[0]) is True


def test_video_gaze_returns_one_frame_per_repetition(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    both = eye.read_video_gaze(3, 649, "fw", columns=("t", "x", "y"))
    assert len(both) == 1 and len(both[0]) == 2500


@pytest.mark.parametrize("video, rep", [(649, 0), (671, 1)])
def test_rows_of_the_gaze_array_are_repetitions(derivative, video, rep):
    """Each of these clips has gaze for one showing; the other row must be empty."""
    array = EyetrackingAccess(root_dir=derivative).read_video_gaze_array(3, video, "fw")
    assert array.shape == (2, 60, 2)
    assert np.isfinite(array[rep]).all()
    assert np.isnan(array[1 - rep]).all()


def test_the_gaze_array_uses_valid_samples_only(derivative):
    """Invalid samples keep finite positions in the files, often far away."""
    eye = EyetrackingAccess(root_dir=derivative)
    before = eye.read_video_gaze_array(3, 649, "fw")[0]
    s = eye.read_samples(3, 4, 3, ("trial_nr", "frame", "valid", "x_deg"))
    movie = s.trial_nr == 2
    half = movie & (s.frame == 5) & (s.index % 3 > 0)       # two thirds of frame 5
    lost = half | (movie & (s.frame == 7))                  # and all of frame 7
    _edit_samples(derivative, valid=np.where(lost, 0, s.valid), x_deg=np.where(lost, 99, s.x_deg))
    after = eye.read_video_gaze_array(3, 649, "fw")[0]
    assert np.isnan(after[7]).all()
    np.testing.assert_allclose(after[5], before[5], atol=0.01)
    others = np.setdiff1d(np.arange(60), [5, 7])
    np.testing.assert_array_equal(after[others], before[others])


def test_each_viewing_says_which_repetition_it_is(derivative):
    # The first showing of video 671 is absent, so its only gaze is repetition 1.
    only = EyetrackingAccess(root_dir=derivative).read_video_gaze(3, 671, "fw")
    assert [g.attrs for g in only] == [{"ses": 4, "run": 3, "trial": 1, "trial_nr": 3, "rep": 1}]


def test_video_gaze_finds_its_own_trials(derivative):
    """With ``by`` it would look up its 0-based index among the raw numbers."""
    eye = EyetrackingAccess(root_dir=derivative)
    only = eye.read_video_gaze(3, 671, "fw")[0]
    pd.testing.assert_frame_equal(only, eye.read_trial_gaze(3, 4, 3, only.attrs["trial"]))
    with pytest.raises(TypeError, match="by"):
        eye.read_video_gaze(3, 671, "fw", by="trial_nr")


def test_subject_may_be_given_as_a_label(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    assert eye.sessions("sub-003") == [4]
    pd.testing.assert_frame_equal(
        eye.read_trial_gaze("sub-003", 4, 3, 0), eye.read_trial_gaze(3, 4, 3, 0))


@pytest.mark.parametrize("ses, run", [("ses-04", "run-03"), ("04", "03"), ("4", "3"), (4.0, 3.0)])
def test_session_and_run_may_be_given_as_labels(derivative, ses, run):
    eye = EyetrackingAccess(root_dir=derivative)
    assert eye.runs(3, ses) == [3]
    pd.testing.assert_frame_equal(eye.read_trial_gaze(3, ses, run, 0), eye.read_trial_gaze(3, 4, 3, 0))


def test_unknown_gaze_columns_are_refused(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    with pytest.raises(ValueError, match=r"\['x_deg', 'bogus'\]; available: \['t'.*'x', 'y'\]"):
        eye.read_trial_gaze(3, 4, 3, 0, columns=["t", "x_deg", "bogus"])


def _edit_samples(derivative, **columns):
    path = (derivative / "derivatives/eyetracking/sub-003/ses-04"
            / f"{_stem(3, 4, 3)}_desc-samples_eyetrack.h5")
    with h5py.File(path, "r+") as handle:
        for name, values in columns.items():
            handle["samples"][name][:] = values


def test_filters_drop_the_same_samples_in_every_unit(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    n = len(eye.read_samples(3, 4, 3, ("t_el",)))
    # Jitter of 10 px per ms is 106 deg/s, well below the limit of 1000 deg/s,
    # although it is 10000 px/s. One sample jumps by 5 deg.
    x_deg = 0.0106 * 5 * (-1.0) ** np.arange(n)
    x_deg[600] += 5.0                                       # 0.5 s into the first movie
    _edit_samples(derivative, x_deg=x_deg, x_px=960 + x_deg / 0.0106)
    for units in ("deg", "px", "video"):
        gaze = eye.read_trial_gaze(3, 4, 3, 0, units=units, apply_filters=True)
        assert np.flatnonzero(~gaze.valid.astype(bool)).tolist() == [499, 500, 501], units
    assert eye.read_trial_gaze(3, 4, 3, 0, units="px").valid.all()


def test_a_blink_just_before_the_movie_also_costs_its_first_samples(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    blink = np.zeros(len(eye.read_samples(3, 4, 3, ("t_el",))))
    blink[80:90] = 1                                        # ends 10 ms before the first movie
    _edit_samples(derivative, blink=blink)
    gaze = eye.read_trial_gaze(3, 4, 3, 0, apply_filters=True)
    dropped = np.flatnonzero(~gaze.valid.astype(bool))
    assert dropped.tolist() == list(range(90))              # 100 ms after the blink ends


@pytest.mark.parametrize("trial", [1.0, np.int64(1), np.float32(1), "1"])
def test_any_whole_number_is_a_trial(derivative, trial):
    eye = EyetrackingAccess(root_dir=derivative)
    pd.testing.assert_frame_equal(eye.read_trial_gaze(3, 4, 3, trial), eye.read_trial_gaze(3, 4, 3, 1))


@pytest.mark.parametrize("trial", [0.5, -0.5, -1, 1.9, float("nan")])
def test_no_other_number_is_rounded_to_a_trial(derivative, trial):
    with pytest.raises(DataNotFoundError, match="No trial"):
        EyetrackingAccess(root_dir=derivative).read_trial_gaze(3, 4, 3, trial)


def test_missing_data_raises(derivative):
    eye = EyetrackingAccess(root_dir=derivative)
    with pytest.raises(DataNotFoundError):
        eye.read_trial_gaze(3, 4, 3, 99)
    with pytest.raises(DataNotFoundError):
        eye.read_video_gaze(3, 1234, "fw")
    with pytest.raises(DataNotFoundError):
        EyetrackingAccess(root_dir=derivative / "nowhere").read_trial_index()


def test_subject_and_facade_expose_the_same_trial_gaze(derivative):
    from AOTaccess.aot_access import AOTAccess

    facade = AOTAccess(root_path=derivative)
    via_facade = facade.read_eye_tracking_trial(3, 4, 3, 0, columns=("t", "x"))
    via_subject = facade.subject(3).get_trial_gaze(4, 3, 0, columns=("t", "x"))
    pd.testing.assert_frame_equal(via_facade, via_subject)


@pytest.mark.cluster
def test_cluster_derivative_matches_the_trial_index(aot_config):
    eye = EyetrackingAccess(config=aot_config)
    if not eye.available():
        pytest.skip("eye-tracking derivative not installed on this dataset copy")
    sessions = eye.sessions(3)
    assert sessions
    ses = sessions[0]
    run = eye.runs(3, ses)[0]
    row = eye.trials(3, ses, run).iloc[0]
    gaze = eye.read_trial_gaze(3, ses, run, int(row.trial), columns=("t", "x", "y", "valid"))
    assert len(gaze) > 100
    assert gaze.t.min() <= 0.01


@pytest.mark.cluster
@pytest.mark.parametrize("sub, ses, run", [(1, 7, 6), (4, 6, 3), (7, 12, 10)])
def test_real_coordinates_and_filters(aot_config, sub, ses, run):
    """Angles are about the fixation mark at (960, 702), not the screen centre."""
    eye = EyetrackingAccess(config=aot_config)
    s = eye.read_samples(sub, ses, run)
    deg_per_px = 11.4472 / 1080
    near = s.x_px.between(-500, 2500) & s.y_px.between(-500, 1600)
    assert near.sum() > 100_000
    assert np.abs(s.x_deg - (s.x_px - 960) * deg_per_px)[near].max() < 1e-3
    assert np.abs(s.y_deg + (s.y_px - 702) * deg_per_px)[near].max() < 1e-3
    assert np.abs(s.v_video - (s.y_px - 324) / 756)[near].max() < 1e-3

    from AOTaccess.eyetracking_access import _filtered_valid
    qc = eye.read_qc().set_index(["sub", "ses", "run"]).loc[(sub, ses, run)]
    assert _filtered_valid(s).mean() == pytest.approx(qc.valid_frac_filtered, abs=2e-5)


@pytest.mark.cluster
def test_real_frames_in_a_blink_are_nan(aot_config):
    """The second viewing of this clip starts in a blink with finite positions 17 degrees away."""
    eye = EyetrackingAccess(config=aot_config)
    second = eye.read_video_gaze(1, 1830, "rv")[1]
    start = second[second.frame == 0]
    assert not start.valid.any() and start.x.median() < -10
    array = eye.read_video_gaze_array(1, 1830, "rv")
    assert np.isnan(array[1, 0]).all()
    assert np.nanmax(np.abs(array)) < 6


@pytest.mark.cluster
def test_real_trial_numbers_and_blink_samples(aot_config):
    eye = EyetrackingAccess(config=aot_config)
    index = eye.read_trial_index()
    assert (index.trial_nr == index.trial + 2).all()
    assert index.groupby(["sub", "ses", "run"]).ngroups == 959
    assert index.groupby(["sub", "ses", "run"]).size().eq(84).all()
    assert eye.read_qc().included.sum() == 938
    # n_blinks counts samples; the movie phase of blanks is 2.5 s like any other
    samples = eye.read_samples(4, 6, 3, ("trial_nr", "phase", "blink"))
    movie = samples[samples.phase == 1].groupby("trial_nr").blink.agg(["sum", "size"])
    trials = eye.trials(4, 6, 3)
    assert movie.loc[1, "size"] > 14_000                   # the lead-in of the run, not a movie
    movie = movie.drop(1)
    assert movie.index.tolist() == trials.trial_nr.tolist()
    assert movie["sum"].tolist() == trials.n_blinks.tolist() and trials.n_blinks.max() > 100
    assert movie["size"][trials.is_blank.to_numpy()].between(2400, 2600).all()

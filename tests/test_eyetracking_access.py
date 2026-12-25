"""Eye-tracking access: synthetic derivative fixture plus a cluster smoke test."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from AOTaccess.config import Config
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
    array = eye.read_video_gaze_array(3, 649, "fw")
    assert array.shape == (1, 60, 2)
    assert np.isfinite(array).any()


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

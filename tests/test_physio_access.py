"""Heart and breathing access: made-up recordings plus tests on the real store.

The made-up heart speeds up and slows down with a known course, the made-up chest
breathes every 4 s, so every value the reader returns can be worked out by hand.
"""

import gzip
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline

from AOTaccess.config import Config
from AOTaccess.errors import ConfigError, DataNotFoundError
from AOTaccess.physio_access import (
    LEAD_VOLUMES,
    STEP_S,
    VOLUME_S,
    PhysioAccess,
    cardiac_response,
    respiration_response,
)

RATE = 100.0
START = -30.0
VOLUMES = 60
END = VOLUMES * VOLUME_S
BAD = (50.0, 54.0)  # beats in here are not good
BREATH_S = 4.0
ONSETS = np.array([14.4, 18.0, 21.6, 51.0])
LATE_S = 0.25  # by which the second recording unit writes a beat too late


def _beat_times():
    """A heart around 70 beats per min whose rate waxes and wanes."""
    times = [START + 0.3]
    while times[-1] < END + 1:
        times.append(times[-1] + 0.86 + 0.08 * np.sin(2 * np.pi * times[-1] / 23.0))
    return np.array(times)


def _beats():
    t = _beat_times()
    good = (t < BAD[0]) | (t > BAD[1])
    found = pd.DataFrame(
        {
            "onset": t,
            "onset_shape": t + 0.01,
            "interval": np.r_[np.nan, np.diff(t)],
            "amplitude": 1000.0,
            "likeness": 0.99,
            "found_a": True,
            "found_b": True,
            "found_scanner": True,
            "good": good,
            "good_interval": np.r_[False, good[1:] & good[:-1]],
        }
    )
    # the second bump of a wave, seen by one detector only: never a beat
    bump = found.iloc[20:30].assign(
        onset=lambda d: d["onset"] + 0.3, found_a=False, good=False, good_interval=False
    )
    return pd.concat([found, bump]).sort_values("onset", ignore_index=True)


def _breaths():
    start = np.arange(START + 1, END, BREATH_S)
    table = pd.DataFrame(
        {
            "inhale_onset": start,
            "exhale_onset": start + 1.5,
            "duration": BREATH_S,
            "depth": 1000.0 + 100.0 * np.sin(start / 5.0),
            "good": True,
        }
    )
    table.loc[(start > 30) & (start < 36), "good"] = False
    return table


def _belt(t):
    """Up for 1.5 s, down for 2.5 s."""
    within = (t - START - 1) % BREATH_S
    return 1000 * np.where(within < 1.5, within / 1.5, (BREATH_S - within) / 2.5)


def _write_run(root, stem, folder, late=0.0):
    """The files of a run. ``late``: its recording unit writes every beat this much later."""
    folder = root / folder
    folder.mkdir(parents=True, exist_ok=True)
    t = START + np.arange(int((END - START) * RATE)) / RATE
    trigger = np.zeros(len(t), dtype=int)
    trigger[np.round((np.arange(VOLUMES) * VOLUME_S - START) * RATE).astype(int)] = 1
    lines = [
        f"{int(1000 * np.sin(a))}\t{int(b)}\t{c}"
        for a, b, c in zip(t, _belt(t), trigger)
    ]
    lines[5] = "n/a\tn/a\t0"
    with gzip.open(folder / f"{stem}_recording-pulsebelt_physio.tsv.gz", "wt") as out:
        out.write("\n".join(lines) + "\n")
    about = {
        "SamplingFrequency": RATE,
        "StartTime": START,
        "Columns": ["cardiac", "respiratory", "trigger"],
        "PulseUnit": "unit496" if late else "unit500",
        "PulseLaterBy": late,
    }
    path = folder / f"{stem}_recording-pulsebelt_physio.json"
    path.write_text(json.dumps(about))
    beats = _beats()
    beats["onset"] += late
    for name, table in (("beats", beats), ("breaths", _breaths())):
        path = folder / f"{stem}_desc-{name}_physio.tsv"
        table.to_csv(path, sep="\t", index=False, na_rep="n/a")


def _qc_row(ses, task, run, **changes):
    row = {
        "sub": 3,
        "ses": ses,
        "task": task,
        "run": run,
        "log_present": True,
        "n_volumes_expected": VOLUMES,
        "pulse_usable": True,
        "variability_usable": True,
        "belt_usable": True,
        "reason": np.nan,
    }
    return row | changes


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """One video run, a video run that was not recorded, and localizers."""
    root = tmp_path_factory.mktemp("dataset")
    store = root / "derivatives" / "physio"
    _write_run(store, "sub-003_ses-04_task-AOT_run-03", "sub-003/ses-04")
    _write_run(store, "sub-003_ses-pRF_task-pRF_run-01", "sub-003/ses-pRF", LATE_S)
    for task in ("Dur", "fLoc"):
        stem = f"sub-003_ses-fLocDur_task-{task}_run-01"
        _write_run(store, stem, "sub-003/ses-fLocDur")
    trials = pd.DataFrame(
        {
            "sub": 3,
            "ses": 4,
            "run": 3,
            "task": "AOT",
            "trial_nr": np.arange(len(ONSETS)) + 2,
            "stimulus": ["649_fw", "<NA>_nan", "671_rv", "12_fw"],
            "trial": np.arange(len(ONSETS)),
            "video": [649, np.nan, 671, 12],
            "direction": ["fw", np.nan, "rv", "fw"],
            "rep": [0, np.nan, 1, 0],
            "is_blank": [False, True, False, False],
            "onset_movie_scan": ONSETS,
            "clock_certain": [True, True, False, True],
            "cardiac_phase_rad": [1.0, 2.0, np.nan, np.nan],
            "cardiac_phase_aligned_rad": [1.5, 2.5, np.nan, np.nan],
        }
    )
    trials.to_csv(store / "trials.tsv", sep="\t", index=False, na_rep="n/a")
    qc = [
        _qc_row(4, "AOT", 3),
        _qc_row(4, "AOT", 4, log_present=False, pulse_usable=False, reason="no log"),
        _qc_row("pRF", "pRF", 1, variability_usable=False),
        _qc_row("fLocDur", "Dur", 1),
        _qc_row("fLocDur", "fLoc", 1),
    ]
    pd.DataFrame(qc).to_csv(store / "qc_runs.tsv", sep="\t", index=False, na_rep="n/a")
    return root


@pytest.fixture
def physio(dataset):
    return PhysioAccess(root_dir=dataset)


# ----------------------------------------------------------------------
# tables and files
# ----------------------------------------------------------------------
def test_sessions_and_runs_are_those_with_a_recording(physio):
    assert physio.available()
    assert physio.sessions(3) == [4]
    assert physio.sessions("sub-003", task="fLoc") == ["fLocDur"]
    assert physio.runs(3, 4) == [3]  # run 4 was not recorded
    assert physio.runs(3, "ses-pRF") == [1]
    assert physio.sessions(5) == []


def test_tables_keep_blank_trials_and_session_types(physio):
    trials = physio.trials(3, 4, 3)
    assert list(trials["stimulus"]) == ["649_fw", "<NA>_nan", "671_rv", "12_fw"]
    assert trials["direction"].isna().tolist() == [False, True, False, False]
    qc = physio.read_qc()
    assert set(qc["ses"]) == {4, "pRF", "fLocDur"}
    assert len(qc[(qc["ses"] == 4) & qc["pulse_usable"]]) == 1


def test_recording_is_on_the_scan_clock_and_lost_samples_are_nan(physio):
    recording = physio.read_recording(3, 4, 3)
    assert list(recording) == ["t_scan", "pulse", "belt", "volume"]
    assert recording["t_scan"].iloc[0] == START
    volumes = recording.loc[recording["volume"] == 1, "t_scan"]
    assert np.allclose(volumes, np.arange(VOLUMES) * VOLUME_S, atol=1 / RATE)
    assert recording["pulse"].isna().sum() == recording["belt"].isna().sum() == 1


def test_a_session_with_two_tasks_asks_which(physio):
    with pytest.raises(ValueError, match="Dur"):
        physio.read_beats(3, "fLocDur", 1)
    assert len(physio.read_beats(3, "fLocDur", 1, task="fLoc")) > 100
    assert physio.read_beats(3, "pRF", 1)["good"].dtype == bool


def test_missing_data_raises_with_identifiers(physio, dataset):
    with pytest.raises(DataNotFoundError, match="run=4"):
        physio.read_recording(3, 4, 4)
    with pytest.raises(DataNotFoundError, match="run=4"):
        physio.nuisance_regressors(3, 4, 4)
    with pytest.raises(DataNotFoundError):
        physio.trials(3, 4, 9)
    with pytest.raises(DataNotFoundError):
        physio.runs(3, 11)
    elsewhere = PhysioAccess(root_dir=dataset / "nowhere")
    assert not elsewhere.available()
    with pytest.raises(DataNotFoundError):
        elsewhere.read_trial_index()


# ----------------------------------------------------------------------
# around a video
# ----------------------------------------------------------------------
def test_trial_window_is_the_video_plus_padding(physio):
    recording, beats = physio.read_trial_physio(3, 4, 3, 0, pad=(1.0, 0.5))
    assert recording["t"].iloc[0] == pytest.approx(-1.0, abs=1 / RATE)
    assert recording["t"].iloc[-1] == pytest.approx(3.0, abs=2 / RATE)
    assert np.allclose(recording["t_scan"] - recording["t"], ONSETS[0])
    expected = _beat_times()
    inside = (expected >= ONSETS[0] - 1) & (expected < ONSETS[0] + 3)
    assert np.allclose(beats["t"], expected[inside] - ONSETS[0])
    by_number = physio.read_trial_physio(3, 4, 3, 2, pad=(1.0, 0.5), by="trial_nr")
    pd.testing.assert_frame_equal(by_number.beats, beats)


def test_trial_without_a_certain_onset_is_refused(physio):
    with pytest.raises(DataNotFoundError, match="clock_certain"):
        physio.read_trial_physio(3, 4, 3, 2)
    with pytest.raises(DataNotFoundError, match="present: 0-3"):
        physio.read_trial_physio(3, 4, 3, 99)
    with pytest.raises(ValueError):
        physio.read_trial_physio(3, 4, 3, 0, by="nonsense")


# ----------------------------------------------------------------------
# phase, rate, variability
# ----------------------------------------------------------------------
def test_cardiac_phase_is_linear_between_beats_and_nan_in_gaps(physio):
    beats = _beat_times()
    k = 25  # next to waves that only one detector saw
    share = np.array([0.0, 0.25, 0.999])
    phase = physio.cardiac_phase(3, 4, 3, beats[k] + share * np.diff(beats)[k])
    assert np.allclose(phase, 2 * np.pi * share, atol=1e-6)
    outside = [START - 5, 52.0, END + 60, np.nan]
    assert np.isnan(physio.cardiac_phase(3, 4, 3, outside)).all()
    assert physio.cardiac_phase(3, 4, 3, np.zeros((2, 3))).shape == (2, 3)
    assert np.ndim(physio.cardiac_phase(3, 4, 3, 10.0)) == 0


def test_phases_of_the_late_unit_are_aligned_unless_asked_otherwise(physio):
    """The same heart, once written in time (videos) and once a quarter of a second late."""
    times = np.linspace(5, 45, 60)
    right = physio.cardiac_phase(3, 4, 3, times)
    assert physio.pulse_later_by(3, 4, 3) == 0
    assert physio.pulse_later_by(3, "pRF", 1) == LATE_S
    assert np.allclose(physio.cardiac_phase(3, "pRF", 1, times), right, atol=1e-6)
    logged = physio.cardiac_phase(3, "pRF", 1, times, aligned=False)
    assert np.allclose(logged, physio.cardiac_phase(3, 4, 3, times - LATE_S), atol=1e-6)
    assert np.abs(np.exp(1j * logged) - np.exp(1j * right)).min() > 1
    same = physio.cardiac_phase(3, 4, 3, times, aligned=False)
    assert np.array_equal(same, right)
    fast = [f"cardiac_{f}_{m}" for m in (1, 2) for f in ("cos", "sin")]
    noise = [physio.nuisance_regressors(3, *key)[fast] for key in ((4, 3), ("pRF", 1))]
    pd.testing.assert_frame_equal(*noise, atol=1e-6)


def test_breathing_phase_in_time_and_in_depth(physio):
    start = 11.0  # a good breath: in for 1.5 s, out for 2.5 s
    times = start + np.array([0.0, 0.75, 1.5, 2.75])
    even = physio.respiratory_phase(3, 4, 3, times)
    assert np.allclose(even, np.pi * np.array([0, 0.5, 1, 1.5]), atol=1e-6)
    # this chest fills and empties evenly, so depth says the same (but for the smoothing)
    middle = start + np.array([0.75, 2.75])
    depth = physio.respiratory_phase(3, 4, 3, middle, method="depth")
    assert np.allclose(depth, np.pi * np.array([0.5, 1.5]), atol=0.15)
    for method in ("time", "depth"):
        gap = physio.respiratory_phase(3, 4, 3, [33.0], method=method)
        assert np.isnan(gap).all()
    with pytest.raises(ValueError):
        physio.respiratory_phase(3, 4, 3, times, method="nonsense")


def test_heart_rate_is_sixty_over_the_interval(physio):
    beats = _beat_times()
    middle = (beats[1:] + beats[:-1]) / 2
    rate = physio.heart_rate(3, 4, 3, middle[10:20])
    assert np.allclose(rate, 60 / np.diff(beats)[10:20])
    assert np.isnan(physio.heart_rate(3, 4, 3, 52.0))


def test_variability_equals_the_textbook_formula(physio):
    beats = _beat_times()
    inside = beats[(beats >= 10) & (beats <= 30)]
    interval = np.diff(inside)
    row = physio.heart_rate_variability(3, 4, 3, (10, 30)).iloc[0]
    assert row["rmssd_ms"] == pytest.approx(
        1000 * np.sqrt(np.mean(np.diff(interval) ** 2))
    )
    assert row["sdnn_ms"] == pytest.approx(1000 * np.std(interval, ddof=1))
    assert row["heart_rate_per_min"] == pytest.approx(60 / interval.mean())
    assert row["n_differences"] == len(interval) - 1 == row["n_intervals"] - 1
    assert row["variability_usable"]


def test_variability_needs_enough_good_intervals(physio):
    windows = [(10, 30), (45, 65), (10, 14)]
    table = physio.heart_rate_variability(3, 4, 3, windows)
    assert table["rmssd_ms"].notna().tolist() == [True, False, False]
    assert table["n_intervals"].tolist()[1] > 10  # counted, also when not enough
    loose = physio.heart_rate_variability(3, 4, 3, windows, min_coverage=0.5)
    assert loose["rmssd_ms"].notna().tolist() == [True, True, False]
    # a change is never taken across the gap
    before, after = (45, BAD[0]), (BAD[1], 65)
    parts = physio.heart_rate_variability(
        3, 4, 3, [before, after], min_differences=1, min_coverage=0
    )
    assert loose["n_differences"][1] == parts["n_differences"].sum()


def test_whole_windows_ask_for_every_interval_they_touch(physio):
    beats = _beat_times()
    last_good = beats[beats < BAD[0]][-1]
    windows = [(20, 23.6), (last_good - 4, last_good + 0.1)]
    options = {"min_differences": 1, "min_coverage": 0}
    plain = physio.heart_rate_variability(3, 4, 3, windows, **options)
    whole = physio.heart_rate_variability(3, 4, 3, windows, whole=True, **options)
    assert plain["rmssd_ms"].notna().all()
    assert whole["rmssd_ms"].notna().tolist() == [True, False]
    with pytest.raises(ValueError):
        physio.heart_rate_variability(3, 4, 3, [1, 2, 3])


def test_variability_carries_the_verdict_of_the_run(physio):
    table = physio.heart_rate_variability(3, "pRF", 1, (10, 30))
    assert not table["variability_usable"].any()


# ----------------------------------------------------------------------
# nuisance regressors
# ----------------------------------------------------------------------
def test_volume_grid_holds_the_phase_at_the_slice(physio):
    slice_time = 0.7
    table = physio.nuisance_regressors(3, 4, 3, "volumes", slice_time)
    assert len(table) == VOLUMES and table.index.name == "t_scan"
    assert np.allclose(table.index, np.arange(VOLUMES) * VOLUME_S)
    phase = physio.cardiac_phase(3, 4, 3, table.index + slice_time)
    assert np.allclose(table["cardiac_cos_1"], np.cos(phase), equal_nan=True)
    assert np.allclose(table["cardiac_sin_2"], np.sin(2 * phase), equal_nan=True)
    assert np.isnan(phase).any()


def test_orders_and_parts_are_optional(physio):
    options = {"heart_rate": False, "respiratory_volume": False}
    table = physio.nuisance_regressors(
        3, 4, 3, cardiac_order=3, respiratory_order=1, **options
    )
    names = [f"cardiac_{f}_{m}" for m in (1, 2, 3) for f in ("cos", "sin")]
    assert list(table) == names + ["respiratory_cos_1", "respiratory_sin_1"]
    slow = physio.nuisance_regressors(3, 4, 3, cardiac_order=0, respiratory_order=0)
    assert list(slow) == ["heart_rate", "respiratory_volume"]


def _explained(y, x):
    """Share of the variance of y that x explains."""
    ok = np.isfinite(x).all(axis=1)
    x = np.column_stack([np.ones(ok.sum()), x[ok]])
    rest = y[ok] - x @ np.linalg.lstsq(x, y[ok], rcond=None)[0]
    return 1 - rest.var() / y[ok].var()


def test_bold_grid_matches_images_made_from_volumes(physio):
    """A slice sees the pulse once per volume and is then drawn at 0.9 s.

    The regressors must explain such a voxel; the phase at the 0.9 s images, which looks
    like the obvious choice, does not.
    """
    slice_time = 0.7
    taken = VOLUME_S * np.arange(-LEAD_VOLUMES, VOLUMES) + slice_time
    beats = _beat_times()
    turns = np.interp(taken, beats, 2 * np.pi * np.arange(len(beats)))
    images = STEP_S * np.arange(np.ceil(END / STEP_S))
    voxel = CubicSpline(taken, np.cos(turns + 0.4))(images)
    table = physio.nuisance_regressors(3, 4, 3, "bold", slice_time)
    assert np.allclose(table.index, images)
    waves = table.filter(like="cardiac_").to_numpy()
    assert _explained(voxel, waves) > 0.99
    phase = physio.cardiac_phase(3, 4, 3, images)
    direct = np.column_stack([np.cos(phase), np.sin(phase)])
    assert _explained(voxel, direct) < 0.3


def test_gaps_are_nan_or_marked_never_filled_silently(physio):
    table = physio.nuisance_regressors(3, 4, 3)
    gap = (table.index > BAD[0]) & (table.index < BAD[1])
    assert table.loc[gap, "cardiac_cos_1"].isna().all()
    assert table.loc[gap, "respiratory_cos_1"].notna().all()
    marked = physio.nuisance_regressors(3, 4, 3, gaps="mark")
    assert marked.notna().all().all()
    names = ["cardiac", "respiratory", "heart_rate", "respiratory_volume"]
    assert list(marked)[-4:] == [f"{name}_missing" for name in names]
    missing = table["cardiac_cos_1"].isna()
    assert (marked["cardiac_missing"] == missing).all()
    assert (marked.loc[missing, "cardiac_cos_1"] == 0).all()
    kept = table.columns
    pd.testing.assert_frame_equal(marked[kept].where(table.notna()), table)


def test_slow_regressors_follow_rate_and_response(physio):
    """Against a plain sum over the response, from the beats themselves."""
    table = physio.nuisance_regressors(3, 4, 3, "volumes", heart_rate=True)
    beats = _beat_times()
    fine = np.arange(START, END, 0.05)
    count = np.interp(np.stack([fine - 3, fine + 3]), beats, np.arange(len(beats)))
    rate = 60 * (count[1] - count[0]) / 6
    lag = np.arange(0, 50, 0.05)
    rows = table.index[table.index < BAD[0] - 3]
    past = np.interp(rows.to_numpy()[:, None] - lag, fine, rate)
    expected = np.sum((past - rate.mean()) * cardiac_response(lag), axis=1) * 0.05
    # the reader takes the mean over the good beats only: a constant difference
    difference = table.loc[rows, "heart_rate"] - expected
    assert expected.std() > 10
    assert difference.std() < 0.02 * expected.std()


def test_min_known_decides_how_much_may_be_missing(physio):
    strict = physio.nuisance_regressors(3, 4, 3, min_known=1.0)
    loose = physio.nuisance_regressors(3, 4, 3, min_known=0.0)
    usual = physio.nuisance_regressors(3, 4, 3)
    count = [t["heart_rate"].notna().sum() for t in (strict, usual, loose)]
    assert count[0] < count[1] <= count[2] == len(usual)


def test_responses_have_their_published_shape():
    t = np.arange(0, 40, 0.1)
    heart, breath = cardiac_response(t), respiration_response(t)
    assert t[heart.argmax()] == pytest.approx(4.3, abs=0.3)
    assert t[heart.argmin()] == pytest.approx(12.3, abs=0.5)
    assert t[breath.argmax()] == pytest.approx(3.1, abs=0.4)
    assert t[breath.argmin()] == pytest.approx(15.5, abs=1.0)


def test_wrong_options_are_refused(physio):
    for options in ({"grid": "frames"}, {"gaps": "fill"}, {"slice_time": 1.6}):
        with pytest.raises(ValueError):
            physio.nuisance_regressors(3, 4, 3, **options)


# ----------------------------------------------------------------------
# facade and subject
# ----------------------------------------------------------------------
def test_subject_and_facade_expose_the_same_data(dataset):
    from AOTaccess.aot_access import AOTAccess

    facade = AOTAccess(root_path=dataset)
    subject = facade.subject(3)
    assert subject.has_physio() and not facade.subject(5).has_physio()
    a = facade.read_physio_trial(3, 4, 3, 0)
    b = subject.get_trial_physio(4, 3, 0)
    pd.testing.assert_frame_equal(a.recording, b.recording)
    pd.testing.assert_frame_equal(a.beats, b.beats)
    a = facade.read_nuisance_regressors(3, 4, 3)
    b = subject.get_nuisance_regressors(4, 3)
    pd.testing.assert_frame_equal(a, b)
    phase = subject.get_cardiac_phase(4, 3)
    assert np.allclose(phase, [1.5, 2.5, np.nan, np.nan], equal_nan=True)
    phase = subject.get_cardiac_phase(4, 3, aligned=False)
    assert np.allclose(phase, [1.0, 2.0, np.nan, np.nan], equal_nan=True)
    direct = subject.physio.cardiac_phase(3, 4, 3, [10.0])
    assert np.array_equal(subject.get_cardiac_phase(4, 3, [10.0]), direct)


def test_settings_from_before_this_store_still_serve_the_rest(tmp_path):
    from AOTaccess.aot_access import AOTAccess

    source = Config(root_dir=None).settings_path
    old = tmp_path / "settings.yml"
    shutil.copy(source, old)
    lines = [x for x in old.read_text().splitlines() if "physio:" not in x]
    old.write_text("\n".join(lines))
    facade = AOTAccess(config=Config(settings_path=old))
    with pytest.raises(ConfigError):
        facade.physio_access.read_qc()


# ----------------------------------------------------------------------
# the real store
# ----------------------------------------------------------------------
@pytest.fixture
def real(aot_config):
    physio = PhysioAccess(config=aot_config)
    if not physio.available():
        pytest.skip("physiology derivative not installed on this dataset copy")
    return physio


def _some_runs(physio):
    """One video run with a recording per subject, from the middle of the list."""
    qc = physio.read_qc()
    rows = qc[(qc["task"] == "AOT") & qc["log_present"]]
    for _, group in rows.groupby("sub"):
        row = group.iloc[len(group) // 2]
        yield int(row["sub"]), int(row["ses"]), int(row["run"])


@pytest.mark.cluster
def test_cluster_values_at_video_onsets_equal_the_trial_table(real):
    for key in _some_runs(real):
        trials = real.trials(*key)
        trials = trials[trials["clock_certain"]]
        onset = trials["onset_movie_scan"].to_numpy()
        before = real.heart_rate_variability(*key, np.column_stack([onset - 20, onset]))
        for found, column in (
            (real.cardiac_phase(*key, onset), "cardiac_phase_aligned_rad"),
            (real.cardiac_phase(*key, onset, aligned=False), "cardiac_phase_rad"),
            (real.respiratory_phase(*key, onset), "breathing_phase_rad"),
            (60 / real.heart_rate(*key, onset), "interval_0_s"),
            (before["heart_rate_per_min"], "heart_rate_20s_per_min"),
            (before["rmssd_ms"] / 1000, "rmssd_20s_ms"),
        ):
            stored = trials[column].to_numpy(dtype=float)
            stored = stored / 1000 if column.endswith("_ms") else stored
            # the files hold microseconds
            assert np.allclose(found, stored, atol=3e-5, equal_nan=True), (key, column)


@pytest.mark.cluster
def test_cluster_regressors_have_one_row_per_image(real, aot_config):
    from AOTaccess.preproced_access import PreprocedAccess

    bold = PreprocedAccess(config=aot_config)
    sub, ses, run = next(_some_runs(real))
    for ses_, run_, task in ((ses, run, "AOT"), ("pRF", 1, "pRF")):
        table = real.nuisance_regressors(sub, ses_, run_, gaps="mark")
        image = bold.read_func(sub, ses_, run_, task=task)
        assert len(table) == image.shape[3]
        assert np.isfinite(table.to_numpy()).all()

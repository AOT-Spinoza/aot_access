"""Read the heart rate and breathing derivative.

The derivative (``derivatives/physio``) holds, for every run the scanner made a
recording of, the finger pulse and the breathing belt, the time of every heartbeat
and breath, and two dataset-wide tables (``trials.tsv``, ``qc_runs.tsv``). This class
reads them and answers the questions usually asked of them:

    from AOTaccess.physio_access import PhysioAccess

    physio = PhysioAccess()
    trials = physio.trials(1, 7, 2)                      # heart and breath per video
    beats = physio.read_beats(1, 7, 2)                   # every heartbeat of the run
    phase = physio.cardiac_phase(1, 7, 2, [12.0, 15.6])  # at any time
    noise = physio.nuisance_regressors(1, 7, 2)          # for the preprocessed BOLD

Time: every time is ``t_scan``, seconds from the first volume of the experiment, the
clock of the same name in the eye-tracking derivative. The preprocessed images
(``rec-nordicstc``, one image per 0.9 s) start at ``t_scan`` 0. The raw images
(``rec-original``, ``rec-nordic``, one volume per 1.6 s) start three volumes earlier.

Phase: a heartbeat is the steepest rise of the pulse *at the finger*, which comes later
than the heart's contraction by an amount that differs between people. Fit sine and
cosine of the phase per participant; do not compare phases between participants.

Two recording units: one of them (``unit496``) writes every heartbeat about 0.25 s later
than the other (``unit500``), and five participants have sessions with both. The methods
that give a phase take this out unless you say ``aligned=False``. The lists of beats
hold the times as they were logged.

Gaps: where a beat or a breath cannot be trusted the methods return NaN. Nothing is
filled in unless you ask for it.
"""

from __future__ import annotations

import json
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.naming import fmt_run, fmt_ses, fmt_sub

#: Seconds per volume of the raw images.
VOLUME_S = 1.6
#: Seconds per image of the preprocessed series.
STEP_S = 0.9
#: Raw volumes before the first volume of the experiment (``t_scan`` 0).
LEAD_VOLUMES = 3
#: Seconds a video is on the screen.
VIDEO_S = 2.5
#: Image series that :meth:`PhysioAccess.nuisance_regressors` can match.
GRIDS = ("bold", "volumes")
#: Names in the files, and the names used here.
RECORDING_COLUMNS = {"cardiac": "pulse", "respiratory": "belt", "trigger": "volume"}

_LEAD_S = 30.0  # recordings start this long before t_scan 0
_FINE_S = 0.1  # time step for the slow regressors
_WINDOW_S = 6.0  # window for heart rate and breathing volume (Chang et al. 2009)
_RESPONSE_S = 50.0  # the respiration response is over by then
_BELT_HZ = 1.0  # breathing is slower than this


class TrialPhysio(NamedTuple):
    """Recording and heartbeats around one video."""

    recording: pd.DataFrame
    beats: pd.DataFrame


class PhysioAccess:
    """Access to heartbeats, breaths and measures per video trial."""

    def __init__(self, root_dir=None, config=None):
        """
        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self._trials = None
        self._qc = None

    @property
    def root(self):
        """Folder of the derivative.

        Looked up on use, so that a settings file from before this store existed
        still serves the rest of the library.
        """
        return self.config.path("physio")

    # ------------------------------------------------------------------
    # discovery and dataset-level tables
    # ------------------------------------------------------------------
    def available(self):
        """``True`` if the derivative is present in this dataset copy."""
        return (self.root / "trials.tsv").exists()

    def read_trial_index(self):
        """One row per video trial of every run (``trials.tsv``), cached.

        The keys ``sub``, ``ses``, ``run``, ``trial_nr`` and ``trial`` are those of the
        eye-tracking table. ``trials.json`` in the dataset explains every column.
        Measures are NaN where beats or breaths cannot be trusted.
        """
        if self._trials is None:
            self._trials = self._read_table("trials.tsv")
        return self._trials

    def read_qc(self):
        """One row per planned run, also without a recording (``qc_runs.tsv``), cached.

        ``ses`` holds integers for the video sessions and strings for the localizers,
        as everywhere in this library. ``log_present`` says whether there is a
        recording; ``pulse_usable``, ``variability_usable`` and ``belt_usable`` are the
        verdicts, ``reason`` puts them in words. ``pulse_unit`` names the recording
        unit.
        """
        if self._qc is None:
            table = self._read_table("qc_runs.tsv", dtype={"ses": str})
            table["ses"] = pd.Series([_session(s) for s in table["ses"]], dtype=object)
            self._qc = table
        return self._qc

    def _read_table(self, name, **kwargs):
        path = self.root / name
        if not path.exists():
            raise DataNotFoundError(
                f"Physiology derivative not found: {path}. "
                "This store ships as derivatives/physio; see the data manual."
            )
        return _read_tsv(path, **kwargs)

    def sessions(self, sub, task="AOT"):
        """Sessions of one subject with a recording.

        Args:
            sub: Subject number.
            task (str): ``"AOT"`` for the video sessions (default), or a localizer:
                ``"pRF"``, ``"fLoc"`` or ``"Dur"``.
        """
        qc = self.read_qc()
        rows = qc[
            (qc["sub"] == _subject(sub)) & (qc["task"] == task) & qc["log_present"]
        ]
        return sorted(set(rows["ses"]))

    def runs(self, sub, ses, task=None):
        """Runs of one session with a recording (``task`` as in :meth:`read_recording`)."""
        qc = self.read_qc()
        rows = qc[
            (qc["sub"] == _subject(sub))
            & (qc["ses"] == _session(ses))
            & (qc["task"] == self._task(ses, task))
            & qc["log_present"]
        ]
        return sorted(int(run) for run in rows["run"])

    def trials(self, sub, ses, run):
        """The trials of one video run: a slice of :meth:`read_trial_index`."""
        index = self.read_trial_index()
        rows = index[
            (index["sub"] == _subject(sub))
            & (index["ses"] == _session(ses))
            & (index["run"] == int(run))
        ]
        if rows.empty:
            raise DataNotFoundError(
                f"No trials for sub={sub} ses={ses} run={run} "
                f"in {self.root / 'trials.tsv'}"
            )
        return rows.reset_index(drop=True)

    def _qc_row(self, sub, ses, run, task):
        qc = self.read_qc()
        rows = qc[
            (qc["sub"] == _subject(sub))
            & (qc["ses"] == _session(ses))
            & (qc["run"] == int(run))
            & (qc["task"] == self._task(ses, task))
        ]
        if rows.empty:
            raise DataNotFoundError(
                f"No run sub={sub} ses={ses} run={run} task={task} "
                f"in {self.root / 'qc_runs.tsv'}"
            )
        return rows.iloc[0]

    def _task(self, ses, task):
        """The task of a session, when it holds only one."""
        if task is not None:
            return task
        qc = self.read_qc()
        tasks = sorted(set(qc.loc[qc["ses"] == _session(ses), "task"]))
        if not tasks:
            raise DataNotFoundError(
                f"No session ses={ses} in {self.root / 'qc_runs.tsv'}"
            )
        if len(tasks) > 1:
            raise ValueError(
                f"Session {ses} holds several tasks; pass task= one of {tasks}"
            )
        return tasks[0]

    # ------------------------------------------------------------------
    # files of one run
    # ------------------------------------------------------------------
    def _path(self, ending, sub, ses, run, task):
        task = self._task(ses, task)
        sub_t, ses_t = fmt_sub(_subject(sub)), fmt_ses(_session(ses))
        name = f"sub-{sub_t}_ses-{ses_t}_task-{task}_run-{fmt_run(int(run))}_{ending}"
        path = self.root / f"sub-{sub_t}" / f"ses-{ses_t}" / name
        if not path.exists():
            raise DataNotFoundError(
                f"No heart and breathing recording: {path} "
                f"(sub={sub}, ses={ses}, run={run}, task={task}). Some runs were never "
                "recorded; see log_present in read_qc()."
            )
        return path

    def read_recording(self, sub, ses, run, task=None):
        """Finger pulse and breathing belt of one run, as recorded.

        Args:
            sub: Subject number.
            ses: Session: a number, or ``"pRF"`` / ``"fLocDur"``.
            run: Run number.
            task (str): Needed only for ``"fLocDur"``, which holds two tasks:
                ``"fLoc"`` and ``"Dur"``.

        Returns:
            pandas.DataFrame: ``t_scan`` in seconds (from 30 s before the first volume),
            ``pulse`` and ``belt`` (no unit, unfiltered; NaN where the scanner lost
            samples; a larger ``belt`` is a wider chest), and ``volume``, 1 at the sample
            in which a volume starts. A few runs lack one of these marks; volume ``i``
            always starts at 1.6 ``i``.

        Raises:
            DataNotFoundError: The run was not recorded.
        """
        ending = "recording-pulsebelt_physio"
        path = self._path(f"{ending}.tsv.gz", sub, ses, run, task)
        about = json.loads(
            self._path(f"{ending}.json", sub, ses, run, task).read_text()
        )
        table = _read_tsv(path, names=about["Columns"], header=None)
        table = table.rename(columns=RECORDING_COLUMNS)
        t = about["StartTime"] + np.arange(len(table)) / about["SamplingFrequency"]
        table.insert(0, "t_scan", t)
        return table

    def read_beats(self, sub, ses, run, task=None):
        """Every wave of the finger pulse in one run.

        ``onset`` is the time of the beat. Use beats with ``good`` and intervals with
        ``good_interval``; ``desc-beats_physio.json`` in the dataset explains the rule
        and the other columns. Arguments as in :meth:`read_recording`.
        """
        table = _read_tsv(self._path("desc-beats_physio.tsv", sub, ses, run, task))
        flags = ["found_a", "found_b", "found_scanner", "good", "good_interval"]
        return table.astype({name: bool for name in flags})

    def read_breaths(self, sub, ses, run, task=None):
        """Every breath in one run.

        ``inhale_onset``, ``exhale_onset``, ``duration`` (to the next ``inhale_onset``),
        ``depth`` (no unit; compare within a run only) and ``good``. Arguments as in
        :meth:`read_recording`.
        """
        table = _read_tsv(self._path("desc-breaths_physio.tsv", sub, ses, run, task))
        return table.astype({"good": bool})

    # ------------------------------------------------------------------
    # around one video
    # ------------------------------------------------------------------
    def read_trial_physio(self, sub, ses, run, trial, pad=(2.0, 2.0), *, by="trial"):
        """Recording and heartbeats around one video.

        Args:
            sub: Subject number.
            ses: Session number.
            run: Run number.
            trial (int): The ``trial`` column of :meth:`AOTSubject.trial_table`, from 0.
                Pass ``by="trial_nr"`` for the number in ``events.tsv``.
            pad (tuple): Seconds to add before the video starts and after it ends, as in
                :meth:`EyetrackingAccess.read_trial_gaze`; the video itself lasts 2.5 s.
            by (str): ``"trial"`` or ``"trial_nr"``.

        Returns:
            TrialPhysio: ``(recording, beats)``, the tables of :meth:`read_recording`
            and :meth:`read_beats` cut to the window, each with a first column ``t``:
            seconds from the start of the video.

        Raises:
            DataNotFoundError: No such trial, no recording, or a trial whose start
                cannot be placed on the scanner's clock (``clock_certain`` is False).
        """
        if by not in ("trial", "trial_nr"):
            raise ValueError("by must be 'trial' (counted from 0) or 'trial_nr'")
        trials = self.trials(sub, ses, run)
        match = trials[trials[by] == int(trial)]
        where = f"sub={sub} ses={ses} run={run}"
        if match.empty:
            raise DataNotFoundError(
                f"No trial {trial} (by {by}) in {where}; "
                f"{by} present: {trials[by].min()}-{trials[by].max()}"
            )
        row = match.iloc[0]
        if not row["clock_certain"]:
            raise DataNotFoundError(
                f"The start of trial {trial} in {where} cannot be placed on the "
                "scanner's clock (clock_certain is False)"
            )
        onset = float(row["onset_movie_scan"])
        first, last = onset - abs(float(pad[0])), onset + VIDEO_S + abs(float(pad[1]))
        recording = self.read_recording(sub, ses, run)
        beats = self.read_beats(sub, ses, run)
        return TrialPhysio(
            _cut(recording, "t_scan", onset, first, last),
            _cut(beats, "onset", onset, first, last),
        )

    # ------------------------------------------------------------------
    # phase and rate at any time
    # ------------------------------------------------------------------
    def pulse_later_by(self, sub, ses, run, task=None):
        """Seconds by which this run's recording unit writes a heartbeat later than
        ``unit500``: 0 or about 0.25. Arguments as in :meth:`read_recording`."""
        ending = "recording-pulsebelt_physio.json"
        about = json.loads(self._path(ending, sub, ses, run, task).read_text())
        return float(about["PulseLaterBy"])

    def cardiac_phase(self, sub, ses, run, times, task=None, *, aligned=True):
        """Where in the heart cycle the given times lie.

        Args:
            sub: Subject number.
            ses: Session.
            run: Run number.
            times: Times in ``t_scan`` (s), any shape.
            task (str): As in :meth:`read_recording`.
            aligned (bool): Take out the delay between the two recording units (see
                :meth:`pulse_later_by`), so that all sessions of a participant can be
                used together. ``False`` gives the phase as logged, which must not be
                pooled over the units.

        Returns:
            numpy.ndarray: Phase in rad, same shape as ``times``: 0 at the steepest rise
            of the pulse at the finger, 2 pi at the next, linear in between. NaN where
            the beats before and after are not both good. At the start of a video this
            is ``cardiac_phase_aligned_rad`` of :meth:`read_trial_index`, or
            ``cardiac_phase_rad`` with ``aligned=False``.
        """
        start, stop = _good_intervals(self.read_beats(sub, ses, run, task))
        later = self.pulse_later_by(sub, ses, run, task) if aligned else 0.0
        return _cardiac_phase(start, stop, np.asarray(times, dtype=float) + later)

    def respiratory_phase(self, sub, ses, run, times, *, method="time", task=None):
        """Where in the breath the given times lie.

        Args:
            sub: Subject number.
            ses: Session.
            run: Run number.
            times: Times in ``t_scan`` (s), any shape.
            method (str): ``"time"`` runs evenly in time from the start of breathing in
                (0) to the start of breathing out (pi) to the next start (2 pi); this is
                ``breathing_phase_rad`` of :meth:`read_trial_index`. ``"depth"`` follows
                how full the chest is, as RETROICOR does (Glover et al. 2000): the
                belt's rank among all samples of the run, 0 to pi while breathing in
                and pi to 2 pi while breathing out.
            task (str): As in :meth:`read_recording`.

        Returns:
            numpy.ndarray: Phase in rad, same shape as ``times``; NaN outside good
            breaths.
        """
        if method not in ("time", "depth"):
            raise ValueError("method must be 'time' or 'depth'")
        breaths = self.read_breaths(sub, ses, run, task)
        if method == "time":
            return _breathing_phase(breaths, times)
        return _depth_phase(self.read_recording(sub, ses, run, task), breaths, times)

    def heart_rate(self, sub, ses, run, times, task=None):
        """Heart rate (per min) at the given times: 60 over the interval between beats.

        NaN where the interval that holds the time is not good. For the mean over a
        window use :meth:`heart_rate_variability`. Arguments as in
        :meth:`cardiac_phase`.
        """
        start, stop = _good_intervals(self.read_beats(sub, ses, run, task))
        times = np.asarray(times, dtype=float)
        rate = np.r_[60.0 / (stop - start), np.nan]  # the last one answers "none"
        return rate[_holding(start, stop, times)]

    def heart_rate_variability(
        self,
        sub,
        ses,
        run,
        windows,
        *,
        min_differences=10,
        min_coverage=0.8,
        whole=False,
        task=None,
    ):
        """Heart rate and its variability from beat to beat in any windows of a run.

        RMSSD is the root mean square of the change from one interval between beats to
        the next. With few changes it is very uncertain (about 22 percent with ten), and
        a single trial holds only one to a handful. The defaults are those of
        ``rmssd_20s_ms`` in ``trials.tsv``.

        Args:
            sub: Subject number.
            ses: Session.
            run: Run number.
            windows: Pairs ``(start, stop)`` in ``t_scan`` (s), or one pair.
            min_differences (int): Changes between neighbouring good intervals that a
                window must hold; n changes need at least n + 1 good intervals.
            min_coverage (float): Share of the window that good intervals must fill.
            whole (bool): Instead of ``min_coverage``, ask that every interval that
                touches the window is good. With ``min_differences=1`` and windows from
                one video to the next this gives ``rmssd_trial_ms``.
            task (str): As in :meth:`read_recording`.

        Returns:
            pandas.DataFrame: One row per window: ``start``, ``stop``, ``rmssd_ms``,
            ``sdnn_ms``, ``heart_rate_per_min`` (NaN when a window does not hold
            enough), ``n_intervals``, ``n_differences``, ``coverage``, and
            ``variability_usable``: whether the pulse of this run was good and its beats
            were timed exactly enough for the two measures of variability. Do not use
            them where it is False.
        """
        windows = np.atleast_2d(np.asarray(windows, dtype=float))
        if windows.ndim != 2 or windows.shape[1] != 2:
            raise ValueError("windows must be pairs (start, stop)")
        onset, good = _found_beats(self.read_beats(sub, ses, run, task))
        rows = [
            _variability(onset, good, start, stop, min_differences, min_coverage, whole)
            for start, stop in windows
        ]
        table = pd.DataFrame(rows, columns=_VARIABILITY_COLUMNS)
        table["variability_usable"] = bool(
            self._qc_row(sub, ses, run, task)["variability_usable"]
        )
        return table

    # ------------------------------------------------------------------
    # nuisance regressors
    # ------------------------------------------------------------------
    def nuisance_regressors(
        self,
        sub,
        ses,
        run,
        grid="bold",
        slice_time=0.0,
        *,
        cardiac_order=2,
        respiratory_order=2,
        heart_rate=True,
        respiratory_volume=True,
        gaps="nan",
        min_known=0.8,
        task=None,
    ):
        """What heartbeat and breathing may add to the BOLD signal of one run.

        Fast part (RETROICOR, Glover et al. 2000): sines and cosines of the cardiac
        phase and of the breathing phase at the moment a slice was taken. Slow part:
        heart rate convolved with the cardiac response (Chang et al. 2009) and breathing
        volume per time convolved with the respiration response (Birn et al. 2008).

        Which images each grid matches:

        * ``"bold"``: the series resampled to one image per 0.9 s: ``rec-nordicstc`` and
          ``rec-nonnordicstc`` in the raw data and everything in
          ``derivatives/aot_prep`` (370 images; 340 in a pRF run).
        * ``"volumes"``: ``rec-original`` and ``rec-nordic``, one volume per 1.6 s,
          *without their first three volumes*: row 0 is the fourth volume of the file
          (208 rows; 191 in a pRF run).

        A slice was taken once per 1.6 s in both. The heart beats faster than that, so
        what a voxel shows is a slow alias of the pulse, and the 0.9 s images hold that
        alias, drawn through the volumes with a cubic spline. The ``"bold"`` regressors
        are made in the same way: phase at each volume, then the same spline. Phase
        taken directly at the 0.9 s images would not fit them at all.
        The 0.25 s by which one recording unit writes heartbeats late are taken out.

        Args:
            sub: Subject number.
            ses: Session.
            run: Run number.
            grid (str): ``"bold"`` or ``"volumes"``.
            slice_time (float): When the slice was taken, in seconds from the start of a
                volume: its entry in ``SliceTiming`` of the ``rec-original`` sidecar. It
                matters for both grids. After alignment to the anatomy a voxel no longer
                belongs to one slice; one value for all voxels then still catches most.
            cardiac_order (int): Harmonics of the cardiac phase; 0 for none.
            respiratory_order (int): Harmonics of the breathing phase; 0 for none.
            heart_rate (bool): Add the heart rate regressor.
            respiratory_volume (bool): Add the breathing volume regressor.
            gaps (str): ``"nan"`` leaves NaN where beats or breaths are not good.
                ``"mark"`` puts 0 there and adds a column of 0 and 1 for each part, for
                example ``cardiac_missing``, that is 1 in those rows; put it in the
                model too. It is all 0 when nothing is missing.
            min_known (float): A slow regressor looks back 20 s (heart rate) to 50 s
                (breathing). It is given where at least this share of the response's
                weight falls on measured values; the rest counts as the run's mean.
            task (str): As in :meth:`read_recording`.

        Returns:
            pandas.DataFrame: One row per image, indexed by its time ``t_scan``. Columns
            ``cardiac_cos_1``, ``cardiac_sin_1``, ..., ``respiratory_cos_1``, ...,
            ``heart_rate`` (from beats per min) and ``respiratory_volume`` (from the
            run's median volume per time). Not scaled; the model needs its own constant.
        """
        if grid not in GRIDS:
            raise ValueError(f"grid must be one of {GRIDS}")
        if gaps not in ("nan", "mark"):
            raise ValueError("gaps must be 'nan' or 'mark'")
        if not 0 <= slice_time < VOLUME_S:
            raise ValueError(f"slice_time must be from 0 to {VOLUME_S} s")
        n_volumes = int(self._qc_row(sub, ses, run, task)["n_volumes_expected"])
        taken = VOLUME_S * np.arange(-LEAD_VOLUMES, n_volumes) + slice_time
        if grid == "bold":
            images = STEP_S * np.arange(np.ceil(n_volumes * VOLUME_S / STEP_S))
            seen = images
        else:
            images = VOLUME_S * np.arange(n_volumes)
            seen = images + slice_time

        def fast(phase, order, name):
            """Harmonics of a phase, as the images hold them."""
            waves = _harmonics(phase, order, name)
            if grid == "volumes":
                return waves.iloc[LEAD_VOLUMES:].to_numpy(), list(waves)
            return _resample(waves.to_numpy(), taken, images), list(waves)

        beats = self.read_beats(sub, ses, run, task)
        breaths = self.read_breaths(sub, ses, run, task)
        end = n_volumes * VOLUME_S
        parts = {}
        if cardiac_order:
            later = self.pulse_later_by(sub, ses, run, task)
            phase = _cardiac_phase(*_good_intervals(beats), taken + later)
            parts["cardiac"] = fast(phase, cardiac_order, "cardiac")
        if respiratory_order:
            recording = self.read_recording(sub, ses, run, task)
            phase = _depth_phase(recording, breaths, taken)
            parts["respiratory"] = fast(phase, respiratory_order, "respiratory")
        if heart_rate:
            start, stop = _good_intervals(beats)
            rate = _rate(start, stop, np.full(len(start), 60.0), end)
            course = _convolve(rate, cardiac_response, seen, min_known)
            parts["heart_rate"] = course[:, None], ["heart_rate"]
        if respiratory_volume:
            start, stop, depth = _good_breaths(breaths)
            usual = np.median(depth / (stop - start)) if len(depth) else 1.0
            rate = _rate(start, stop, depth / usual, end)
            course = _convolve(rate, respiration_response, seen, min_known)
            parts["respiratory_volume"] = course[:, None], ["respiratory_volume"]
        table = pd.DataFrame(index=pd.Index(images, name="t_scan"))
        for part, (values, names) in parts.items():
            if gaps == "mark":
                missing = np.isnan(values).any(axis=1)
                values = np.where(missing[:, None], 0.0, values)
                table[f"{part}_missing"] = missing.astype(float)
            table[names] = values
        markers = [name for name in table if name.endswith("_missing")]
        return table[[name for name in table if name not in markers] + markers]


# ----------------------------------------------------------------------
# responses of the BOLD signal
# ----------------------------------------------------------------------
def cardiac_response(t):
    """BOLD response to a change in heart rate (Chang et al. 2009)."""
    t = np.asarray(t, dtype=float)
    dip = 16 / np.sqrt(2 * np.pi * 9) * np.exp(-0.5 * (t - 12) ** 2 / 9)
    return 0.6 * t**2.7 * np.exp(-t / 1.6) - dip


def respiration_response(t):
    """BOLD response to a deeper breath (Birn et al. 2008)."""
    t = np.asarray(t, dtype=float)
    dip = 0.0023 * t**3.54 * np.exp(-t / 4.25)
    return 0.6 * t**2.1 * np.exp(-t / 1.6) - dip


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
_VARIABILITY_COLUMNS = (
    "start",
    "stop",
    "rmssd_ms",
    "sdnn_ms",
    "heart_rate_per_min",
    "n_intervals",
    "n_differences",
    "coverage",
)


def _subject(sub):
    """Subject number from ``1``, ``"001"`` or ``"sub-001"``."""
    return int(fmt_sub(sub))


def _session(ses):
    """Session as an integer (videos) or a string (localizers)."""
    label = fmt_ses(ses)
    return int(label) if label.isdigit() else label


def _read_tsv(path, **kwargs):
    """Tab-separated table in which only ``n/a`` means empty."""
    return pd.read_csv(
        path, sep="\t", na_values=["n/a"], keep_default_na=False, **kwargs
    )


def _cut(table, column, onset, first, last):
    """Rows between two times, with the time from the onset as first column."""
    rows = table[(table[column] >= first) & (table[column] < last)]
    rows = rows.reset_index(drop=True)
    rows.insert(0, "t", rows[column] - onset)
    return rows


def _found_beats(beats):
    """Times of the waves both detectors found, and whether the interval before is good."""
    found = beats[beats["found_a"] & beats["found_b"]]
    return found["onset"].to_numpy(dtype=float), found["good_interval"].to_numpy(bool)


def _good_intervals(beats):
    """Start and end of every good interval between two beats."""
    onset, good = _found_beats(beats)
    return onset[:-1][good[1:]], onset[1:][good[1:]]


def _good_breaths(breaths):
    """Start, end and depth of every good breath."""
    good = breaths[breaths["good"]]
    start = good["inhale_onset"].to_numpy(dtype=float)
    return (
        start,
        start + good["duration"].to_numpy(dtype=float),
        good["depth"].to_numpy(dtype=float),
    )


def _holding(start, stop, times):
    """Which stretch holds each time; -1 for none."""
    if not len(start):
        return np.full(np.shape(times), -1)
    index = np.searchsorted(start, times, side="right") - 1
    return np.where((index >= 0) & (times < stop[index]), index, -1)


def _cardiac_phase(start, stop, times):
    """Phase between two good beats, linear in time; NaN elsewhere."""
    times = np.asarray(times, dtype=float)
    k = _holding(start, stop, times)
    phase = np.full(times.shape, np.nan)
    inside = k >= 0
    k = k[inside]
    phase[inside] = 2 * np.pi * (times[inside] - start[k]) / (stop[k] - start[k])
    return phase


def _breathing_phase(breaths, times):
    """Phase of the breath, linear in time within breathing in and breathing out."""
    times = np.asarray(times, dtype=float)
    start, stop, _ = _good_breaths(breaths)
    turn = breaths.loc[breaths["good"], "exhale_onset"].to_numpy(dtype=float)
    k = _holding(start, stop, times)
    phase = np.full(times.shape, np.nan)
    inside = k >= 0
    k, t = k[inside], times[inside]
    phase[inside] = np.where(
        t < turn[k],
        np.pi * (t - start[k]) / (turn[k] - start[k]),
        np.pi + np.pi * (t - turn[k]) / (stop[k] - turn[k]),
    )
    return phase


def _depth_phase(recording, breaths, times):
    """Phase of the breath from how full the chest is (Glover et al. 2000)."""
    times = np.asarray(times, dtype=float)
    start, stop, _ = _good_breaths(breaths)
    turn = breaths.loc[breaths["good"], "exhale_onset"].to_numpy(dtype=float)
    k = _holding(start, stop, times)
    phase = np.full(times.shape, np.nan)
    inside = k >= 0
    if not inside.any():
        return phase
    t = recording["t_scan"].to_numpy()
    belt = recording["belt"].to_numpy(dtype=float)
    known = np.isfinite(belt)
    rate = (len(t) - 1) / (t[-1] - t[0])
    low = butter(2, _BELT_HZ, "low", fs=rate, output="sos")
    smooth = sosfiltfilt(low, np.interp(t, t[known], belt[known]))
    usable = np.sort(smooth[_holding(start, stop, t) >= 0])
    height = np.interp(times[inside], t, smooth)
    share = np.searchsorted(usable, height, side="right") / len(usable)
    breathing_in = times[inside] < turn[k[inside]]
    phase[inside] = np.where(breathing_in, np.pi * share, 2 * np.pi - np.pi * share)
    return phase


def _variability(onset, good, start, stop, min_differences, min_coverage, whole):
    """One row of :meth:`PhysioAccess.heart_rate_variability`."""
    first = int(np.searchsorted(onset, start, side="left"))
    last = int(np.searchsorted(onset, stop, side="right"))
    beats, fine = onset[first:last], good[first:last].copy()
    fine[:1] = False  # the interval that ends in the first beat began before the window
    interval = np.diff(beats)
    change = np.diff(interval)[fine[2:] & fine[1:-1]]
    interval = interval[fine[1:]]
    coverage = float(interval.sum() / (stop - start))
    if whole:
        enough = first >= 1 and last < len(onset) and good[first : last + 1].all()
    else:
        enough = coverage >= min_coverage
    rmssd = sdnn = rate = np.nan
    if enough and len(change) >= max(1, min_differences):
        rmssd = float(1000 * np.sqrt(np.mean(change**2)))
        sdnn = float(1000 * interval.std(ddof=1))
        rate = float(60 / interval.mean())
    return start, stop, rmssd, sdnn, rate, len(interval), len(change), coverage


def _harmonics(phase, order, name):
    """Cosine and sine of the phase and its multiples."""
    waves = {}
    for m in range(1, order + 1):
        waves[f"{name}_cos_{m}"] = np.cos(m * phase)
        waves[f"{name}_sin_{m}"] = np.sin(m * phase)
    return pd.DataFrame(waves)


def _resample(values, taken, images):
    """From the volumes to the 0.9 s images, as the images themselves were made.

    A cubic spline through all volumes. It needs a bridge over missing volumes; every
    image with a missing volume among the two before and the two after it is NaN.
    """
    known = np.isfinite(values).all(axis=1)
    if known.sum() < 2:
        return np.full((len(images), values.shape[1]), np.nan)
    bridged = np.stack(
        [np.interp(taken, taken[known], column[known]) for column in values.T], axis=1
    )
    # the last image can lie behind the last volume; the spline then leans on copies of it
    after = taken[-1] + VOLUME_S * np.arange(1, 5)
    spline = CubicSpline(
        np.r_[taken, after], np.concatenate([bridged, np.repeat(bridged[-1:], 4, 0)])
    )
    before = np.searchsorted(taken, images, side="right") - 1
    near = np.clip(before[:, None] + np.arange(-1, 3), 0, len(taken) - 1)
    return np.where(known[near].all(axis=1)[:, None], spline(images), np.nan)


def _rate(start, stop, amount, end):
    """Amount per second in the 6 s around each moment, on a fine grid.

    ``amount`` belongs to the stretch from ``start`` to ``stop`` and is spread evenly over
    it. NaN where good stretches fill less than half of the 6 s.
    """
    moments = np.arange(-_LEAD_S, end + _FINE_S, _FINE_S)
    if not len(start):
        return pd.Series(np.nan, index=moments)
    nothing = np.zeros(len(start))
    edges = np.maximum.accumulate(np.stack([start, stop], axis=1).ravel())
    seconds = np.cumsum(np.stack([nothing, stop - start], axis=1).ravel())
    total = np.cumsum(np.stack([nothing, amount], axis=1).ravel())
    from_, to = moments - _WINDOW_S / 2, moments + _WINDOW_S / 2
    covered = np.interp(to, edges, seconds) - np.interp(from_, edges, seconds)
    inside = np.interp(to, edges, total) - np.interp(from_, edges, total)
    enough = covered >= _WINDOW_S / 2
    rate = np.full(len(moments), np.nan)
    rate[enough] = inside[enough] / covered[enough]
    return pd.Series(rate, index=moments)


def _convolve(rate, response, at, min_known):
    """Convolve a course with a response; NaN where too little of it was measured."""
    known = rate.notna().to_numpy()
    if not known.any():
        return np.full(len(at), np.nan)
    kernel = response(np.arange(0, _RESPONSE_S, _FINE_S))
    weight = np.abs(kernel) / np.abs(kernel).sum()
    course = (rate - rate.mean()).fillna(0.0).to_numpy()
    result = np.convolve(course, kernel)[: len(course)] * _FINE_S
    share = np.convolve(known.astype(float), weight)[: len(course)]
    result[share < min_known] = np.nan
    return np.interp(at, rate.index.to_numpy(), result)


__all__ = [
    "PhysioAccess",
    "TrialPhysio",
    "cardiac_response",
    "respiration_response",
    "VOLUME_S",
    "STEP_S",
    "LEAD_VOLUMES",
    "VIDEO_S",
    "GRIDS",
    "RECORDING_COLUMNS",
]

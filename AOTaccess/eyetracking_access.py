"""Read the released eye-tracking derivative.

The derivative (``derivatives/eyetracking``) holds one HDF5 file of 1000 Hz
samples per run, a per-run trial and event table, and two dataset-wide indexes
(``trials.tsv``, ``qc_runs.tsv``). This class turns those into per-trial and
per-video gaze, which is the usual way to use the data:

    from AOTaccess.eyetracking_access import EyetrackingAccess

    eye = EyetrackingAccess()
    gaze = eye.read_trial_gaze(sub=3, ses=4, run=3, trial=2)      # one trial
    both = eye.read_video_gaze(sub=3, video=649, direction="fw")  # both viewings

Time bases: ``t_exp`` is the experiment clock (the base of ``events.tsv``
``onset``), ``t_el`` the EyeLink clock and ``t_scan`` seconds from the first
logged scanner pulse. Returned frames add a ``t`` column measured from the
requested phase onset in seconds.

Coordinates: ``deg`` (default) is visual angle about the **fixation mark**, the
centre of the displayed movie rectangle at display pixel (960, 702), with the
linear display-pixel convention (0.010599 deg/px, y up); ``px`` is EyeLink screen
pixels (y down); ``video`` is 0-1 inside the clip rectangle (origin top-left).
The clip spans +-5.698 x +-4.007 deg, so a gaze in the corners of the video sits
near those limits.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError

#: Columns in the HDF5 ``samples`` group.
SAMPLE_COLUMNS = (
    "t_el", "t_exp", "t_scan", "x_px", "y_px", "x_deg", "y_deg", "u_video", "v_video",
    "pupil_raw", "pupil_interp", "pupil_bp", "valid", "blink", "saccade",
    "trial_nr", "phase", "frame",
)
#: Phase identifiers as stored in the derivative.
PHASES = {"fix_pre": 0, "movie": 1, "fix_post": 2}
#: Gaze columns addressable by unit.
UNITS = {"deg": ("x_deg", "y_deg"), "px": ("x_px", "y_px"), "video": ("u_video", "v_video")}
#: Columns returned by :meth:`read_trial_gaze` unless ``columns`` is given.
DEFAULT_COLUMNS = ("t", "x", "y", "pupil_interp", "valid", "blink", "saccade", "frame")


class EyetrackingAccess:
    """Trial-resolved access to the released eye-tracking derivative."""

    def __init__(self, root_dir=None, config=None):
        """
        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self.root = self.config.path("eyetracking")
        self._trials = None
        self._qc = None

    # ------------------------------------------------------------------
    # discovery and dataset-level tables
    # ------------------------------------------------------------------
    def _require(self, path):
        if not path.exists():
            raise DataNotFoundError(
                f"Eye-tracking derivative not found: {path}. "
                "This store ships as derivatives/eyetracking; see the data manual."
            )
        return path

    def available(self):
        """``True`` if the derivative is present in this dataset copy."""
        return (self.root / "trials.tsv").exists()

    def read_trial_index(self):
        """Dataset-wide trial index (``trials.tsv``), cached.

        One row per trial of every run, with the onsets of all three phases on all
        three time bases plus the per-trial gaze summary.
        """
        if self._trials is None:
            path = self._require(self.root / "trials.tsv")
            self._trials = pd.read_csv(path, sep="\t")
        return self._trials

    def read_qc(self):
        """Per-run quality table (``qc_runs.tsv``), cached."""
        if self._qc is None:
            path = self.root / "qc_runs.tsv"
            self._qc = pd.read_csv(path, sep="\t") if path.exists() else pd.DataFrame()
        return self._qc

    def sessions(self, sub):
        """Sessions with eye-tracking data for one subject."""
        index = self.read_trial_index()
        return sorted(int(s) for s in index.loc[index["sub"] == int(sub), "ses"].unique())

    def runs(self, sub, ses):
        """Runs with eye-tracking data for one session."""
        index = self.read_trial_index()
        rows = index[(index["sub"] == int(sub)) & (index["ses"] == int(ses))]
        return sorted(int(r) for r in rows["run"].unique())

    def trials(self, sub, ses, run):
        """The trial table of one run (columns: see ``schema.TRIAL_COLUMNS``)."""
        index = self.read_trial_index()
        rows = index[(index["sub"] == int(sub)) & (index["ses"] == int(ses))
                     & (index["run"] == int(run))]
        if rows.empty:
            raise DataNotFoundError(f"No eye-tracking trials for sub={sub} ses={ses} run={run}")
        return rows.reset_index(drop=True)

    # ------------------------------------------------------------------
    # per-run files
    # ------------------------------------------------------------------
    def _path(self, kind, sub, ses, run, task="AOT"):
        stem = f"sub-{int(sub):03d}_ses-{int(ses):02d}_task-{task}_run-{int(run):02d}"
        folder = self.root / f"sub-{int(sub):03d}" / f"ses-{int(ses):02d}"
        names = {"samples": f"{stem}_desc-samples_eyetrack.h5",
                 "events": f"{stem}_desc-events_eyetrack.tsv",
                 "qc": f"{stem}_desc-qc_eyetrack.json"}
        return folder / names[kind]

    def read_samples(self, sub, ses, run, columns=None, task="AOT"):
        """One run's samples as a :class:`pandas.DataFrame`.

        Parameters:
            columns (iterable): subset of :data:`SAMPLE_COLUMNS`; default all.
        """
        import h5py

        path = self._require(self._path("samples", sub, ses, run, task))
        wanted = tuple(columns) if columns is not None else SAMPLE_COLUMNS
        unknown = set(wanted) - set(SAMPLE_COLUMNS)
        if unknown:
            raise ValueError(f"Unknown eye-tracking columns: {sorted(unknown)}")
        with h5py.File(path, "r") as handle:
            data = {name: handle["samples"][name][:] for name in wanted}
        return pd.DataFrame(data)

    def read_run_events(self, sub, ses, run, kind=None, task="AOT"):
        """EyeLink blinks, saccades and fixations of one run.

        ``kind`` filters to ``"blink"``, ``"saccade"`` or ``"fixation"``.
        """
        path = self._require(self._path("events", sub, ses, run, task))
        table = pd.read_csv(path, sep="\t")
        if kind is not None:
            table = table[table["kind"] == kind].reset_index(drop=True)
        return table

    def read_run_qc(self, sub, ses, run, task="AOT"):
        """The conversion QC record of one run (clock fit, alignment, inclusion)."""
        import json

        path = self._require(self._path("qc", sub, ses, run, task))
        return json.loads(path.read_text())

    # ------------------------------------------------------------------
    # trial- and video-level convenience
    # ------------------------------------------------------------------
    def read_trial_gaze(self, sub, ses, run, trial, phase="movie", *, pad=(0.0, 0.0),
                        units="deg", columns=None, apply_filters=False, task="AOT",
                        by="trial"):
        """Gaze samples of one trial, relative to the requested phase onset.

        Parameters:
            trial (int): the 0-based movie-event index, i.e. the ``trial`` column of
                :meth:`AOTSubject.trial_table` and of ``trials.tsv``.
                Pass ``by="trial_nr"`` to address the raw ``trial_nr`` of
                ``events.tsv`` instead (it starts at 2: the first two trials are
                the instruction and dummy-waiter trials).
            phase (str): ``"movie"`` (default), ``"fix_pre"`` or ``"fix_post"``.
            pad (tuple): extra seconds to include before and after the phase.
            units (str): ``"deg"`` (default), ``"px"`` or ``"video"``.
            columns (iterable): returned columns; default
                ``("t", "x", "y", "pupil_interp", "valid", "blink", "saccade", "frame")``.
            apply_filters (bool): also apply the published gaze filters
                (blink padding and 1000 deg/s velocity) to ``valid``.
        """
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {sorted(PHASES)}")
        if units not in UNITS:
            raise ValueError(f"units must be one of {sorted(UNITS)}")
        if by not in ("trial", "trial_nr"):
            raise ValueError("by must be 'trial' (0-based movie-event index) or 'trial_nr'")
        trials = self.trials(sub, ses, run)
        match = trials[trials[by] == int(trial)]
        if match.empty:
            raise DataNotFoundError(
                f"No trial {trial} (by {by}) in sub={sub} ses={ses} run={run}; "
                f"{by} present: {int(trials[by].min())}-{int(trials[by].max())}")
        row = match.iloc[0]
        trial_nr = int(row["trial_nr"])
        onset = float(row.get(f"onset_{phase}_el", float("nan")))
        x_name, y_name = UNITS[units]
        samples = self.read_samples(sub, ses, run, ("t_el", "trial_nr", "phase", "pupil_interp",
                                                    "valid", "blink", "saccade", "frame",
                                                    x_name, y_name), task=task)
        # Take every sample of the trial, then window around the requested phase
        # onset: without padding this selects the phase itself, with padding it
        # also reaches into the neighbouring fixation period.
        inside = samples["trial_nr"] == trial_nr
        if not inside.any():
            raise DataNotFoundError(
                f"No eye-tracking samples for trial {trial} in sub={sub} ses={ses} run={run}")
        if not np.isfinite(onset):
            # No onset for this phase (e.g. a missing phase message): anchor on the
            # trial start and return the whole trial rather than nothing.
            onset = float(row["onset_fix_pre_el"])
            window = np.ones(int(inside.sum()), dtype=bool)
        else:
            duration = _phase_duration(row, phase)
            t_all = samples.loc[inside, "t_el"].to_numpy() - onset
            # half-open at the end: the boundary sample belongs to the next phase
            window = (t_all >= -abs(float(pad[0]))) & (t_all < duration + abs(float(pad[1])))
        t = samples.loc[inside, "t_el"].to_numpy() - onset
        subset = samples.loc[inside][window].copy()
        subset.insert(0, "t", t[window])
        subset = subset.rename(columns={x_name: "x", y_name: "y"})
        if apply_filters:
            subset["valid"] = _filtered_valid(subset)
        columns = tuple(columns) if columns is not None else DEFAULT_COLUMNS
        keep = [c for c in columns if c in subset.columns]
        return subset[keep].reset_index(drop=True)

    def read_video_gaze(self, sub, video, direction="fw", **kwargs):
        """Gaze for every viewing of one (video, direction) by one subject.

        Returns a list of DataFrames (one per repetition, matching the order of the
        per-video betas: ``rep`` 0 and 1), because a clip is shown twice.
        """
        index = self.read_trial_index()
        rows = index[(index["sub"] == int(sub)) & (index["video"] == int(video))
                     & (index["direction"] == direction)]
        if rows.empty:
            raise DataNotFoundError(
                f"sub={sub} has no eye-tracking trial for video {video} / {direction}")
        out = []
        for row in rows.sort_values("rep").itertuples(index=False):
            out.append(self.read_trial_gaze(sub, int(row.ses), int(row.run), int(row.trial),
                                            **kwargs))
        return out

    def read_video_gaze_array(self, sub, video, direction="fw", *, sampling="frame",
                              frames=60, units="deg"):
        """Gaze resampled to the video frame grid: ``(n_rep, frames, 2)``.

        Each frame is summarised by the median gaze position of its samples, which
        puts gaze on the same axis as per-frame video features.
        """
        x_name, y_name = UNITS[units]
        stack = []
        for frame in self.read_video_gaze(sub, video, direction,
                                          columns=("t", "frame", "x", "y"), units=units):
            values = np.full((frames, 2), np.nan)
            for index in range(frames):
                block = frame[frame["frame"] == index]
                if len(block):
                    values[index] = (block["x"].median(), block["y"].median())
            stack.append(values)
        return np.stack(stack) if stack else np.empty((0, frames, 2))


def _phase_duration(row, phase):
    """Duration of a phase in seconds, from the trial table's onsets."""
    order = ("fix_pre", "movie", "fix_post")
    position = order.index(phase)
    if position + 1 < len(order):
        return float(row[f"onset_{order[position + 1]}_el"]) - float(row[f"onset_{phase}_el"])
    return 2.5


def _filtered_valid(frame, padding_s=0.100, max_velocity_deg_s=1000.0):
    """The published gaze filters (blink padding, velocity) applied to one trial.

    Kept local to AOTaccess so the API does not depend on the analysis package.
    """
    x = frame["x"].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    keep = frame["valid"].to_numpy().astype(bool) & np.isfinite(x) & np.isfinite(y)
    blink = frame["blink"].to_numpy().astype(bool)
    if blink.any() and padding_s > 0:
        width = max(1, int(round(padding_s * 1000.0)))
        dilated = np.convolve(blink.astype(np.uint8), np.ones(2 * width + 1, dtype=np.uint8),
                              mode="same") > 0
        keep &= ~dilated
    if max_velocity_deg_s and max_velocity_deg_s < np.inf and len(x) > 1:
        t = frame["t"].to_numpy(dtype=float)
        consecutive = keep[1:] & keep[:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            speed = np.hypot(np.diff(x), np.diff(y)) / np.diff(t)
        too_fast = consecutive & np.isfinite(speed) & (speed > max_velocity_deg_s)
        keep[1:] &= ~too_fast
        keep[:-1] &= ~too_fast
    return keep


__all__ = ["EyetrackingAccess", "SAMPLE_COLUMNS", "PHASES", "UNITS", "DEFAULT_COLUMNS"]

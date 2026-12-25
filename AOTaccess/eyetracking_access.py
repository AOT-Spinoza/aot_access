"""Read the released eye-tracking derivative.

The derivative (``derivatives/eyetracking``) holds one HDF5 file of 1000 Hz
samples per run, a per-run trial and event table, and two dataset-wide indexes
(``trials.tsv``, ``qc_runs.tsv``). This class turns those into per-trial and
per-video gaze, which is the usual way to use the data:

    from AOTaccess.eyetracking_access import EyetrackingAccess

    eye = EyetrackingAccess()
    gaze = eye.read_trial_gaze(sub=3, ses=4, run=3, trial=0)      # one trial
    both = eye.read_video_gaze(sub=3, video=649, direction="fw")  # both viewings

Trials are addressed by ``trial``, the position of the event within the run, blanks
included, 0 to 83. It is the column of that name in ``AOTSubject.trial_table()``
and in ``trials.tsv``:

    for row in subject.trial_info(ses=4, run=3).itertuples():
        gaze = eye.read_trial_gaze(3, 4, 3, trial=row.trial)

The number in the raw ``events.tsv`` is another one: ``trial_nr`` runs from 2 to
85, so ``trial_nr = trial + 2``. Pass ``by="trial_nr"`` with it. Without that the
gaze of another trial is returned, and only 84 and 85 raise an error.

959 of the 960 main runs are covered. The recording of sub-006 ses-09 run-02
exists, but its clock did not match the experiment's and it was left out. 938
runs pass quality control (``included`` in :meth:`EyetrackingAccess.read_qc`).

Time bases: ``t_exp`` is the experiment clock (the base of ``events.tsv``
``onset``), ``t_el`` the EyeLink clock and ``t_scan`` seconds from the first
logged scanner pulse. Returned frames add a ``t`` column measured from the
requested phase onset in seconds.

Coordinates: ``deg`` (default) is visual angle about the **fixation mark**, the
centre of the displayed movie rectangle at display pixel (960, 702), with the
linear display-pixel convention (0.010599 deg/px, y up); ``px`` is EyeLink screen
pixels (y down); ``video`` is 0-1 inside the clip rectangle (origin top-left).
The clip spans +-5.698 x +-4.007 deg, so a gaze in the corners of the video sits
near those limits. (The column descriptions in the derivative's ``manifest.yaml``
still say "from the screen centre", which was true of an earlier version. The
stored numbers are relative to the fixation mark, as its README says.)
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.naming import fmt_run, fmt_ses, fmt_sub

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


def _number(sub):
    """``3`` or ``"sub-003"`` as the integer used in the index tables."""
    return int(fmt_sub(sub))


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

        One row per trial of every run, blanks included, with the onsets of all
        three phases on all three time bases plus the per-trial gaze summary over
        the movie phase. ``trial_nr`` and ``trial`` differ by two (see the module
        docstring). ``n_blinks`` is the number of samples inside a blink, so
        milliseconds, not a number of blinks; count those with
        :meth:`read_run_events`.
        """
        if self._trials is None:
            path = self._require(self.root / "trials.tsv")
            self._trials = pd.read_csv(path, sep="\t")
        return self._trials

    def read_qc(self):
        """Per-run quality table (``qc_runs.tsv``), cached. Empty if the file is absent.

        ``included`` marks the runs to use: at least half of the samples are
        valid after the published filters (``valid_frac_filtered``).
        """
        if self._qc is None:
            path = self.root / "qc_runs.tsv"
            self._qc = pd.read_csv(path, sep="\t") if path.exists() else pd.DataFrame()
        return self._qc

    def sessions(self, sub):
        """Sessions with eye-tracking data for one subject."""
        index = self.read_trial_index()
        return sorted(int(s) for s in index.loc[index["sub"] == _number(sub), "ses"].unique())

    def runs(self, sub, ses):
        """Runs with eye-tracking data for one session."""
        index = self.read_trial_index()
        rows = index[(index["sub"] == _number(sub)) & (index["ses"] == int(fmt_ses(ses)))]
        return sorted(int(r) for r in rows["run"].unique())

    def trials(self, sub, ses, run):
        """The rows of :meth:`read_trial_index` that belong to one run."""
        index = self.read_trial_index()
        rows = index[(index["sub"] == _number(sub)) & (index["ses"] == int(fmt_ses(ses)))
                     & (index["run"] == int(fmt_run(run)))]
        if rows.empty:
            raise DataNotFoundError(f"No eye-tracking trials for sub={sub} ses={ses} run={run}")
        return rows.reset_index(drop=True)

    # ------------------------------------------------------------------
    # per-run files
    # ------------------------------------------------------------------
    def _path(self, kind, sub, ses, run, task="AOT"):
        stem = f"sub-{fmt_sub(sub)}_ses-{fmt_ses(ses)}_task-{task}_run-{fmt_run(run)}"
        folder = self.root / f"sub-{fmt_sub(sub)}" / f"ses-{fmt_ses(ses)}"
        names = {"samples": f"{stem}_desc-samples_eyetrack.h5",
                 "events": f"{stem}_desc-events_eyetrack.tsv",
                 "qc": f"{stem}_desc-qc_eyetrack.json"}
        return folder / names[kind]

    def read_samples(self, sub, ses, run, columns=None, task="AOT"):
        """One run's samples as a :class:`pandas.DataFrame`.

        Parameters:
            columns (iterable): subset of :data:`SAMPLE_COLUMNS`; default all.

        The 14 s before the first movie have ``trial_nr`` 1 and also ``phase`` 1.
        To get movies only, select ``trial_nr`` 2 and up as well as ``phase`` 1.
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
                :meth:`~AOTaccess.subject.AOTSubject.trial_table` and of ``trials.tsv``.
            phase (str): ``"movie"`` (default), ``"fix_pre"`` or ``"fix_post"``.
            pad (tuple): extra seconds to include before and after the phase.
            units (str): ``"deg"`` (default), ``"px"`` or ``"video"``.
            columns (iterable): returned columns; default
                ``("t", "x", "y", "pupil_interp", "valid", "blink", "saccade", "frame")``.
            apply_filters (bool): also apply the published gaze filters
                (100 ms blink padding and 1000 deg/s velocity) to ``valid``. The
                same samples are dropped whatever ``units`` is.
            by (str): ``"trial"`` (default), or ``"trial_nr"`` if ``trial`` is the
                raw ``trial_nr`` of ``events.tsv`` (it starts at 2: the first two
                trials are the instruction and dummy-waiter trials).

        Blank trials have a movie phase too: 2.5 s in which no movie was drawn.

        All samples are returned. Where ``valid`` is 0 (a blink, or gaze outside
        the display) ``x`` and ``y`` are often still finite: leave those out.
        """
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {sorted(PHASES)}")
        if units not in UNITS:
            raise ValueError(f"units must be one of {sorted(UNITS)}")
        if by not in ("trial", "trial_nr"):
            raise ValueError("by must be 'trial' (0-based movie-event index) or 'trial_nr'")
        trials = self.trials(sub, ses, run)
        match = trials[trials[by] == float(trial)]     # so 2.5 is no trial, and 2.0 is
        if match.empty:
            raise DataNotFoundError(
                f"No trial {trial} (by {by}) in sub={sub} ses={ses} run={run}; "
                f"{by} present: {int(trials[by].min())}-{int(trials[by].max())}")
        row = match.iloc[0]
        trial_nr = int(row["trial_nr"])
        onset = float(row.get(f"onset_{phase}_el", float("nan")))
        x_name, y_name = UNITS[units]
        names = ["t_el", "trial_nr", "phase", "pupil_interp", "valid", "blink", "saccade",
                 "frame", x_name, y_name]
        if apply_filters and units != "deg":
            names += UNITS["deg"]
        samples = self.read_samples(sub, ses, run, names, task=task)
        if apply_filters:
            samples["valid"] = _filtered_valid(samples)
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
        columns = tuple(columns) if columns is not None else DEFAULT_COLUMNS
        unknown = [c for c in columns if c not in subset.columns]
        if unknown:
            raise ValueError(
                f"Unknown gaze columns {unknown}; available: {list(subset.columns)}. "
                f"read_samples has more, for a whole run.")
        return subset[list(columns)].reset_index(drop=True)

    def read_video_gaze(self, sub, video, direction="fw", **kwargs):
        """Gaze for every viewing of one (video, direction) by one subject.

        A clip is shown twice, so this returns a list of two DataFrames, in the
        order of the per-video betas (``rep`` 0 and 1). The exception is the 70
        clips of the sub-006 run without eye tracking: 68 have one DataFrame,
        which can be ``rep`` 1, and 2 have none and raise DataNotFoundError.
        Each DataFrame says which showing it is in ``.attrs``: ``ses``, ``run``,
        ``trial``, ``trial_nr`` and ``rep``.
        """
        index = self.read_trial_index()
        rows = index[(index["sub"] == _number(sub)) & (index["video"] == int(video))
                     & (index["direction"] == direction)]
        if rows.empty:
            raise DataNotFoundError(
                f"sub={sub} has no eye-tracking trial for video {video} / {direction}")
        out = []
        for row in rows.sort_values("rep").itertuples(index=False):
            gaze = self.read_trial_gaze(sub, int(row.ses), int(row.run), int(row.trial),
                                        by="trial", **kwargs)
            gaze.attrs.update(ses=int(row.ses), run=int(row.run), trial=int(row.trial),
                              trial_nr=int(row.trial_nr), rep=int(row.rep))
            out.append(gaze)
        return out

    def read_video_gaze_array(self, sub, video, direction="fw", *, frames=60, units="deg"):
        """Gaze resampled to the video frame grid: ``(2, frames, 2)``.

        Row ``i`` is the showing with ``rep`` ``i``; one without eye tracking is
        NaN (see :meth:`read_video_gaze`).

        Each frame is summarised by the median gaze position of its valid samples,
        which puts gaze on the same axis as per-frame video features. A frame
        without a valid sample, as during a blink, is NaN.
        """
        out = np.full((2, frames, 2), np.nan)
        for gaze in self.read_video_gaze(sub, video, direction,
                                         columns=("frame", "x", "y", "valid"), units=units):
            valid = gaze[gaze["valid"] == 1]
            for index in range(frames):
                block = valid[valid["frame"] == index]
                if len(block):
                    out[gaze.attrs["rep"], index] = (block["x"].median(), block["y"].median())
        return out


def _phase_duration(row, phase):
    """Duration of a phase in seconds, from the trial table's onsets."""
    order = ("fix_pre", "movie", "fix_post")
    position = order.index(phase)
    if position + 1 < len(order):
        return float(row[f"onset_{order[position + 1]}_el"]) - float(row[f"onset_{phase}_el"])
    return 2.5


def _filtered_valid(frame, padding_s=0.100, max_velocity_deg_s=1000.0):
    """The published gaze filters (blink padding, velocity) applied to a whole run.

    ``frame`` holds consecutive samples with ``x_deg`` and ``y_deg``. The mean of
    the result over a run is ``valid_frac_filtered`` in ``qc_runs.tsv``. Kept
    local to AOTaccess so the API does not depend on the analysis package.
    """
    x = frame["x_deg"].to_numpy(dtype=float)
    y = frame["y_deg"].to_numpy(dtype=float)
    keep = frame["valid"].to_numpy().astype(bool) & np.isfinite(x) & np.isfinite(y)
    blink = frame["blink"].to_numpy().astype(bool)
    if blink.any() and padding_s > 0:
        width = max(1, int(round(padding_s * 1000.0)))
        dilated = np.convolve(blink.astype(np.uint8), np.ones(2 * width + 1, dtype=np.uint8),
                              mode="same") > 0
        keep &= ~dilated
    if max_velocity_deg_s and max_velocity_deg_s < np.inf and len(x) > 1:
        t = frame["t_el"].to_numpy(dtype=float)
        consecutive = keep[1:] & keep[:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            speed = np.hypot(np.diff(x), np.diff(y)) / np.diff(t)
        too_fast = consecutive & np.isfinite(speed) & (speed > max_velocity_deg_s)
        keep[1:] &= ~too_fast
        keep[:-1] &= ~too_fast
    return keep


__all__ = ["EyetrackingAccess", "SAMPLE_COLUMNS", "PHASES", "UNITS", "DEFAULT_COLUMNS"]

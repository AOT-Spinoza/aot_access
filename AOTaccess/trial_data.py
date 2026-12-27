"""One table with everything known about each trial of a subject.

:func:`build_trial_data` takes ``AOTSubject.trial_table()``, one row per movie
event, and adds columns from three other sources. The prefix names the source.

``gaze_`` : eye tracking of that trial (``derivatives/eyetracking``)
    ========================  ==================================================
    ``gaze_included``         the run passed the eye-tracking quality control
    ``gaze_n_samples``        samples in the movie phase, at 1000 Hz
    ``gaze_valid_frac``       fraction of them that are valid (0-1)
    ``gaze_blink_samples``    how many of them fall in a blink. This is the column
                              called ``n_blinks`` in ``trials.tsv``, which counts
                              samples (ms), not blinks
    ``gaze_median_x_deg``     median horizontal gaze from the fixation mark, in
                              degrees, right positive
    ``gaze_median_y_deg``     the same vertically, up positive
    ``gaze_dispersion_deg``   ``sqrt(sd_x**2 + sd_y**2)`` of gaze, in degrees
    ``gaze_median_pupil``     median pupil area (blinks interpolated), EyeLink units
    ========================  ==================================================

    Medians and dispersion are taken over the valid samples, without the extra
    filters of ``read_trial_gaze(apply_filters=True)``, and are missing when no
    sample is valid. Values are given for runs that failed quality control too:
    select with ``table[table.gaze_included]``. A run without eye tracking
    (sub-006 ses-09 run-02) has missing values throughout.

``mem_`` : memory task at the end of the session (``task-memory``)
    ========================  ==================================================
    ``mem_tested``            a picture of this video was in the task
    ``mem_correct``           it was recognised as shown in this session
    ``mem_rt``                time from picture to key press, in seconds
    ========================  ==================================================

    A video is shown four times in its session (twice in each direction) and
    tested once, so four rows share one outcome. Every video in this table was
    shown, so ``mem_correct`` separates hits from misses; the false alarms are in
    :meth:`~AOTaccess.memoryscore_access.MemoryScoreAccess.read_memory_trials`.
    What the keys mean is inferred, see :mod:`AOTaccess.memoryscore_access`.

``online_`` : direction judgements of the clip by online observers
    =========================  ==================================================
    ``online_accuracy``        fraction who named the direction of this clip
    ``online_confidence``      mean confidence, 1-5
    ``online_rt``              mean response time, in seconds
    ``online_dprime``          d-prime of the video, forward against reversed
    ``online_criterion``       criterion; negative means a bias to "forward"
    ``online_dprime_conf``     d-prime from choice and confidence together
    ``online_criterion_conf``  criterion from choice and confidence together
    =========================  ==================================================

    The first three belong to the clip in the direction shown and average all
    observers. The others belong to the video, so they are the same for its
    forward and reversed trials, and use only the observers who passed the
    quality screen.

    ``online_dprime`` and ``online_criterion`` use only the choices. The two
    ``_conf`` columns also use how sure the observers were, so videos that nearly
    everyone judges correctly still differ. They mean the same but are not the
    same numbers: use one set or the other, and never average them. An
    ``online_dprime_conf`` above 4.5 is at the ceiling: observers agree on no
    order among these videos, so treat them as one group. See
    :meth:`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_video_behavior_sdt_confidence`.

Values that do not apply or do not exist are missing (NaN, or ``<NA>`` in the
true/false columns). For blanks that is all of ``mem_`` and ``online_``.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import pandas as pd
import yaml

from AOTaccess.errors import DataNotFoundError
from AOTaccess.memoryscore_access import MemoryScoreAccess
from AOTaccess.naming import fmt_sub
from AOTaccess.stimulus_info_access import StimuliInfoAccess

#: Columns added per source, in order.
GAZE_COLUMNS = (
    "gaze_included", "gaze_n_samples", "gaze_valid_frac", "gaze_blink_samples",
    "gaze_median_x_deg", "gaze_median_y_deg", "gaze_dispersion_deg", "gaze_median_pupil",
)
MEMORY_COLUMNS = ("mem_tested", "mem_correct", "mem_rt")
ONLINE_CLIP_COLUMNS = ("online_accuracy", "online_confidence", "online_rt")
ONLINE_VIDEO_COLUMNS = ("online_dprime", "online_criterion")
ONLINE_VIDEO_CONF_COLUMNS = ("online_dprime_conf", "online_criterion_conf")

_TRUE_FALSE = ("gaze_included", "mem_tested", "mem_correct")
# The C parser reads 2160 files, one per video of a subject, in 1.5 s, the Python one in 12 s.
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def build_trial_data(subject, gaze=True, behavior=True):
    """The trial table of a subject with gaze and behaviour added.

    Parameters:
        subject (AOTSubject): Whose trials to describe.
        gaze (bool): Add the ``gaze_`` columns.
        behavior (bool): Add the ``mem_`` and ``online_`` columns.

    Returns a new :class:`pandas.DataFrame` with exactly the rows of
    ``subject.trial_table()``, in the same order; the columns are described in
    the module docstring. If a source is absent from this copy of the dataset its
    columns are still there, all missing, and one warning says so.
    """
    table = subject.trial_table().copy()
    if gaze:
        table = _add(table, _gaze(subject, table), ["ses", "run", "trial_nr"], GAZE_COLUMNS)
    if behavior:
        stimuli = StimuliInfoAccess(config=subject.config)
        table = _add(table, _memory(subject, table), ["ses", "video"], MEMORY_COLUMNS)
        table = _add(table, _online_clips(stimuli), ["video", "direction"], ONLINE_CLIP_COLUMNS)
        for annotation, read_table, fields, columns in (
            ("behavior_sdt", stimuli.read_behavior_sdt_table, ("dprime", "c"), ONLINE_VIDEO_COLUMNS),
            ("behavior_sdt_confidence", stimuli.read_behavior_sdt_confidence_table,
             ("dprime_conf", "c_conf"), ONLINE_VIDEO_CONF_COLUMNS),
        ):
            source = _online_videos(table, stimuli, annotation, read_table, fields, columns)
            table = _add(table, source, ["video"], columns)
    return table


def _add(table, source, on, columns):
    """``table`` with ``columns`` of ``source`` looked up by the key columns ``on``.

    ``source=None`` gives missing values. Keys must be unique in ``source``
    (pandas raises a MergeError otherwise), so no trial can appear twice.
    """
    if source is None:
        out = table.assign(**{name: float("nan") for name in columns})
    else:
        source = source[on + list(columns)]
        if "video" in on:
            source = source.astype({"video": float})     # as in the trial table, where blanks are NaN
        out = table.merge(source, on=on, how="left", validate="many_to_one")
        out.index = table.index
    return out.astype({c: "boolean" if c in _TRUE_FALSE else float for c in columns})


def _warn_absent(what, error):
    # stacklevel: past this function, the source's function, build_trial_data
    # and AOTSubject.trial_data, to the line that asked for the table
    warnings.warn(f"{what} left empty: {error}", stacklevel=5)


def _gaze(subject, table):
    """Per-trial gaze summary and per-run inclusion of one subject, or None."""
    eye = subject.eyetracking
    try:
        index = eye.read_trial_index()
    except DataNotFoundError as error:
        _warn_absent("gaze_ columns", error)
        return None
    rows = index[index["sub"] == int(fmt_sub(subject.sub))]
    _check_same_trials(table, rows)
    names = {c[len("gaze_"):]: c for c in GAZE_COLUMNS}
    names["n_blinks"] = "gaze_blink_samples"         # it counts samples, see above
    rows = rows.rename(columns=names)
    qc = eye.read_qc()
    if qc.empty:
        _warn_absent("gaze_included", f"{eye.root / 'qc_runs.tsv'} not found")
        return rows.assign(gaze_included=float("nan"))
    qc = qc[["sub", "ses", "run", "included"]].rename(columns={"included": "gaze_included"})
    return rows.merge(qc, on=["sub", "ses", "run"], how="left", validate="many_to_one")


def _check_same_trials(table, rows):
    """Raise unless both tables have the same clip wherever they share a trial."""
    key = ["ses", "run", "trial_nr"]
    both = table.merge(rows[key + ["video", "direction"]], on=key, suffixes=("", "_gaze"))
    clip = both["video"].astype(float).fillna(-1), both["direction"].fillna("blank")
    clip_gaze = both["video_gaze"].astype(float).fillna(-1), both["direction_gaze"].fillna("blank")
    differ = (clip[0] != clip_gaze[0]) | (clip[1] != clip_gaze[1])
    if differ.any():
        first = both[differ].iloc[0]
        raise ValueError(
            f"The eye-tracking index and events.tsv name different clips for {int(differ.sum())} "
            f"trials, first ses={first.ses} run={first.run} trial_nr={first.trial_nr}"
        )


def _memory(subject, table):
    """Memory-task outcome per (session, video) of one subject, or None."""
    memory = MemoryScoreAccess(config=subject.config)
    sessions, absent = [], []
    for ses, trials in table.groupby("ses"):
        try:
            answers = memory.read_memory_responses(subject.sub, ses)
        except DataNotFoundError as error:
            absent.append(error)
            continue
        videos = pd.DataFrame({"ses": ses, "video": sorted(trials["video"].dropna().unique())})
        videos["mem_tested"] = videos["video"].isin(answers["video"])
        # "shown today" is the correct answer for every video of the session
        answers = answers.rename(columns={"response": "mem_correct", "rt": "mem_rt"})
        answers = answers[["video", "mem_correct", "mem_rt"]].astype({"video": float})
        sessions.append(videos.merge(answers, on="video", how="left", validate="one_to_one"))
    if absent:
        _warn_absent(f"mem_ columns of {len(absent)} session(s)", absent[0])
    return pd.concat(sessions, ignore_index=True) if sessions else None


def _online_clips(stimuli):
    """Accuracy, confidence and response time per (video, direction), or None."""
    try:
        clips = stimuli.read_online_behavior_table()
    except DataNotFoundError as error:
        _warn_absent("online_accuracy, online_confidence and online_rt", error)
        return None
    return pd.DataFrame({
        "video": clips["source_id"],
        "direction": clips["direction"].map({"forward": "fw", "backward": "rv"}),
        "online_accuracy": clips["direction_accuracy_raw"],
        "online_confidence": clips["mean_confidence"],
        "online_rt": clips["mean_direction_rt_ms"] / 1000.0,
    })


def _online_videos(table, stimuli, annotation, read_table, fields, columns):
    """``fields`` of a per-video annotation as ``columns``, or None.

    Taken from the condensed table (``read_table``) if the dataset has it.
    Otherwise from the per-video files, which hold the same numbers.
    """
    try:
        # one of the tables has its ids as text, such as "0001"
        values = read_table()[["source_id", *fields]].astype(float).to_numpy()
    except DataNotFoundError:
        shown = [int(v) for v in sorted(table["video"].dropna().unique())]
        # one file per video: the forward and reversed copies have the same values
        paths = [
            stimuli.get_video_annotation_dir(v, "fw") / annotation / f"{annotation}.yaml"
            for v in shown
        ]
        with ThreadPoolExecutor(max_workers=16) as pool:
            found = list(pool.map(lambda path: _read_source(path, fields), paths))
        values = [(v, *source) for v, source in zip(shown, found) if source is not None]
        if not values:
            _warn_absent(" and ".join(columns),
                         f"no {annotation}.yaml under {stimuli.video_annotation_dir}")
            return None
    return pd.DataFrame(values, columns=["video", *columns])


def _read_source(path, fields):
    """``fields`` of the ``source`` block of one file, or None without the file."""
    try:
        return _parse_source(path, fields)
    except FileNotFoundError:
        return None


@lru_cache(maxsize=None)
def _parse_source(path, fields):
    """Cached: the subjects share most videos, and the files do not change."""
    with open(path) as f:
        source = yaml.load(f, Loader=_YAML_LOADER)["source"]
    return tuple(source[name] for name in fields)

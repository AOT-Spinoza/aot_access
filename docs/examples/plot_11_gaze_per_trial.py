"""
Gaze for one trial and one video
================================

The AOT eye-tracking derivative resolves the EyeLink samples onto the experiment's
trial structure, so gaze can be asked for by trial or by video. This example reads one
trial of one run, then both viewings of one clip.

The per-sample HDF5 files hold 1000 Hz data; ``read_trial_gaze`` returns a DataFrame
whose ``t`` column is in seconds from the requested phase onset.
"""

# Authors: the AOT dataset maintainers

import numpy as np

from AOTaccess.aot_access import AOTAccess

###############################################################################
# One subject, one trial
# ---------------------------------------------------------------------------
# ``trial`` is the ``trial_nr`` of the raw ``events.tsv``, also the ``trial_nr``
# column of ``AOTSubject.trial_table``. It counts from 2. (The column named
# ``trial`` counts the events of a run from 0; do not use it here.)
# ``phase="movie"`` returns the 2.5 s of clip presentation; ``phase="fix_pre"``
# returns the fixation period before it. Positions are in degrees from the
# fixation mark, y upwards.

access = AOTAccess()
subject = access.subject(3)

gaze = subject.get_trial_gaze(ses=4, run=3, trial=2, phase="movie")
print(gaze.head())
print(f"{len(gaze)} samples, {gaze.t.min():.2f}-{gaze.t.max():.2f} s")

###############################################################################
# The same clip, both viewings
# ---------------------------------------------------------------------------
# A video is shown twice in each direction. ``get_video_gaze`` returns one DataFrame
# per viewing that has eye tracking. A few viewings have none, so pair gaze and
# betas by ``attrs["rep"]`` and not by the position in the list.

viewings = subject.get_video_gaze(video=649, direction="fw")
betas = subject.get_video_betas(video=649, direction="fw", roi="V1v")
for v in viewings:
    where = v.attrs
    print(f"viewing {where['rep']}: ses {where['ses']}, run {where['run']}, "
          f"trial_nr {where['trial_nr']}, {len(v)} samples, "
          f"mean V1v response {betas[where['rep']].mean():.2f}")

###############################################################################
# Gaze on the video frame grid
# ---------------------------------------------------------------------------
# For relating gaze to per-frame video features, resample to the 60 frames of the
# clip (median position of the valid samples per frame). The shape is always
# (2, 60, 2), and row *i* is viewing *i*, as in ``get_video_betas``. A viewing
# without eye tracking is NaN, and so is a frame without a valid sample.

by_frame = subject.get_video_gaze_array(video=649, direction="fw")
print(f"frame-aligned gaze: {by_frame.shape} (viewings x frames x [x, y] deg)")

###############################################################################
# Which trials have eye tracking, and how good is it
# ---------------------------------------------------------------------------
# ``qc_runs.tsv`` records the clock alignment and the valid-sample fraction per
# run; runs below 0.5 valid samples are flagged instead of dropped.

qc = subject.eyetracking.read_qc()
mine = qc[qc["sub"] == 3]
print(mine[["ses", "run", "valid_frac", "align_median_ms", "included"]].head())

###############################################################################
# Dispersion instead of accuracy
# ---------------------------------------------------------------------------
# The EDFs contain no calibration or validation events, so absolute fixation
# accuracy cannot be recovered. Report the spread of gaze instead:

valid = gaze[gaze.valid == 1]          # leaves out blinks and gaze outside the display
dispersion = np.sqrt(np.var(valid.x) + np.var(valid.y))
print(f"gaze dispersion during the clip: {dispersion:.3f} deg")

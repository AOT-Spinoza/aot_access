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
# License: BSD (3-clause)

import numpy as np

from AOTaccess.aot_access import AOTAccess

###############################################################################
# One subject, one trial
# ---------------------------------------------------------------------------
# ``trial`` is the 0-based movie-event index, the ``trial`` column of
# ``AOTSubject.trial_table``; pass ``by="trial_nr"`` for the raw ``events.tsv``
# number. ``phase="movie"`` returns the 2.5 s of clip presentation;
# ``phase="fix_pre"`` returns the fixation period before it.

access = AOTAccess()
subject = access.subject(3)

gaze = subject.get_trial_gaze(ses=4, run=3, trial=2, phase="movie")
print(gaze.head())
print(f"{len(gaze)} samples, {gaze.t.min():.2f}-{gaze.t.max():.2f} s")

###############################################################################
# The same clip, both presentations
# ---------------------------------------------------------------------------
# A clip is shown twice per subject. ``get_video_gaze`` returns one DataFrame per
# repetition, in the same order as the two timepoints of ``get_video_betas``.

viewings = subject.get_video_gaze(video=649, direction="fw")
print(f"{len(viewings)} viewings, {[len(v) for v in viewings]} samples")

###############################################################################
# Gaze on the video frame grid
# ---------------------------------------------------------------------------
# For relating gaze to per-frame video features, resample to the 60 frames of the
# clip (median gaze position per frame):

by_frame = subject.get_video_gaze_array(video=649, direction="fw")
print(f"frame-aligned gaze: {by_frame.shape} (repetitions x frames x [x, y] deg)")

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
# accuracy cannot be recovered. Report dispersion relative to the run's own median:

dispersion = np.sqrt(np.nanvar(gaze.x) + np.nanvar(gaze.y))
print(f"gaze dispersion during the clip: {dispersion:.3f} deg")

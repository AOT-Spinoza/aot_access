"""
Heartbeats and breathing around the videos
==========================================

The scanner recorded the pulse at a fingertip and a belt around the chest. This example
looks at both around one video, reads where in the heart cycle every video of a run
started, and uses heartbeat and breathing to explain noise in the BOLD signal.
"""

# Authors: the AOT dataset maintainers
# License: BSD (3-clause)

import matplotlib.pyplot as plt
import numpy as np

from AOTaccess.aot_access import AOTAccess

###############################################################################
# Around one video
# ---------------------------------------------------------------------------
# ``trial`` is the ``trial`` column of ``AOTSubject.trial_table``. ``t`` is in seconds
# from the start of the video, which lasts 2.5 s.

SES, RUN = 7, 2
subject = AOTAccess().subject(1)

recording, beats = subject.get_trial_physio(ses=SES, run=RUN, trial=10, pad=(4, 4))
good = beats[beats["good"]]

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 4))
top.plot(recording["t"], recording["pulse"], color="firebrick")
for t in good["t"]:
    top.axvline(t, color="0.7", lw=0.8, zorder=0)
top.set_ylabel("Finger pulse")
bottom.plot(recording["t"], recording["belt"], color="steelblue")
bottom.set_ylabel("Chest belt")
bottom.set_xlabel("Time from the start of the video (s)")
for ax in (top, bottom):
    ax.axvspan(0, 2.5, color="0.93", zorder=-1)
    ax.set_yticks([])
fig.suptitle("Pulse and breathing around one video (grey lines: heartbeats)")
fig.tight_layout()

###############################################################################
# Where in the heart cycle does each video start?
# ---------------------------------------------------------------------------
# One value per trial, in the order of ``trial_info``. NaN means that the beats around
# the start cannot be trusted. Sine and cosine of the phase are the two predictors to
# use in an analysis. The delay between the two recording units is taken out, so the
# sessions of a participant can be used together.

trials = subject.trial_info(ses=SES, run=RUN)
phase = subject.get_cardiac_phase(ses=SES, run=RUN)
trials["heart_sin"], trials["heart_cos"] = np.sin(phase), np.cos(phase)
print(trials[["trial", "video", "direction", "heart_sin", "heart_cos"]].head())
print(f"{np.isfinite(phase).sum()} of {len(phase)} trials have a phase")

###############################################################################
# Heart rate and its variability in windows of your choice
# ---------------------------------------------------------------------------
# Variability needs time: use windows of at least 10 to 30 s.

windows = [(start, start + 30) for start in range(0, 330, 30)]
table = subject.physio.heart_rate_variability(1, SES, RUN, windows)
print(table[["start", "stop", "heart_rate_per_min", "rmssd_ms", "variability_usable"]])

###############################################################################
# Heartbeat and breathing in the BOLD signal
# ---------------------------------------------------------------------------
# One row per 0.9 s image of the preprocessed data. ``gaps="mark"`` puts 0 where nothing
# is known and adds columns that say where; those that are 0 throughout can go.

noise = subject.get_nuisance_regressors(ses=SES, run=RUN, gaps="mark")
noise = noise.loc[:, (noise != 0).any()]
print(noise.shape, list(noise))

bold = subject.preproced.read_func(1, SES, RUN)
bold = np.asarray(bold.dataobj, dtype=np.float32)[subject.get_roi_mask("V1v")].T

###############################################################################
# How much do they explain beyond slow drifts? Compare the residuals of two models.

image = np.linspace(-1, 1, len(noise))
drifts = np.stack([image**k for k in range(4)], axis=1)


def rest(design):
    """What a model leaves unexplained in every voxel."""
    fit = design @ np.linalg.lstsq(design, bold, rcond=None)[0]
    return ((bold - fit) ** 2).sum(axis=0)


explained = 1 - rest(np.column_stack([drifts, noise])) / rest(drifts)
expected = noise.shape[1] / (len(noise) - drifts.shape[1])
print(f"variance explained in V1v: median {np.nanmedian(explained):.3f}")
print(f"expected from as many random regressors: about {expected:.3f}")

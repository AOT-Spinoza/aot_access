"""
Betas in three spaces
=====================

The single-trial betas exist in the subject's volume (``T1w``), on the
subject's own surfaces (``fsnative``) and in the 170,494 grayordinates of the
HCP space (``fsLR``). The rows are the same trials in all three. This example
reads V1 in each space and compares its responses, and then uses ``fsLR`` for
what it is good at: comparing two people.
"""

# %%
# The same ROI in three spaces
# ----------------------------
# One method reads them all. Blank trials have no beta, so there are 720 rows.

import matplotlib.pyplot as plt
import numpy as np

from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
v1 = {}
for space in ("T1w", "fsnative", "fsLR"):
    betas = sub.get_betas(1, roi=["V1v", "V1d"], space=space, zscore=True)
    print(f"V1 in {space:8s}:", betas.shape)
    v1[space] = np.nanmean(betas, axis=1)       # some fsLR locations have no data

# %%
# The mean response of V1 to each trial should hardly depend on the space. The
# two surfaces were sampled from the same volume, at 1.25 mm. The volume here has
# voxels of 2.0 mm, so it differs a little more.

fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, space in zip(axes, ("T1w", "fsLR")):
    r = np.corrcoef(v1[space], v1["fsnative"])[0, 1]
    ax.plot(v1[space], v1["fsnative"], ".", markersize=3)
    ax.set_xlabel(f"V1 response, {space} (z)")
    ax.set_title(f"sub-001 ses-01, 720 trials, r = {r:.3f}")
axes[0].set_ylabel("V1 response, fsnative (z)")
fig.tight_layout()

# %%
# Response reliability, location by location
# ------------------------------------------
# Every video was shown twice in each direction. ``beta_index`` in the trial
# table gives the rows of the two viewings. Their correlation over the 360 clips
# of a session tells how reliable the response of a location is.


def reliability(subject, ses, **where):
    """Correlation between first and second viewing, per location."""
    betas = subject.get_betas(ses, space="fsLR", **where)
    trials = subject.trial_info(ses=ses)
    shown = trials[~trials.is_blank].sort_values(["video", "direction"])
    first = betas[shown.beta_index[shown.rep == 0].astype(int)]
    second = betas[shown.beta_index[shown.rep == 1].astype(int)]
    first = (first - first.mean(axis=0)) / first.std(axis=0)
    second = (second - second.mean(axis=0)) / second.std(axis=0)
    return (first * second).mean(axis=0)


one = reliability(sub, 1)
space = sub.grayordinates()
for name in ("CORTEX_LEFT", "CORTEX_RIGHT", "THALAMUS_LEFT", "HIPPOCAMPUS_LEFT"):
    print(f"{name:18s} median r = {np.nanmedian(one[space.select(name)]):.3f}")

# %%
# The same places in two people
# -----------------------------
# Column *i* of ``fsLR`` is the same place in everyone, so maps of two subjects
# can be compared without any alignment of your own.

two = reliability(AOTSubject(3), 1)
both = space.select("cortex") & np.isfinite(one) & np.isfinite(two)
r = np.corrcoef(one[both], two[both])[0, 1]

fig, ax = plt.subplots(figsize=(4.6, 4))
image = ax.hexbin(one[both], two[both], gridsize=60, bins="log", cmap="viridis")
ax.set_xlabel("reliability, sub-001 (r)")
ax.set_ylabel("reliability, sub-003 (r)")
ax.set_title(f"{both.sum():,} cortical vertices, r = {r:.2f}")
fig.colorbar(image, ax=ax, label="vertices")
fig.tight_layout()

# %%
# Write the maps to a file
# ------------------------
# ``to_cifti`` turns values per grayordinate into a CIFTI file, one map per
# subject. Locations without data stay NaN.

import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "reliability.dscalar.nii"
    image = sub.to_cifti([one, two], path, names=["sub-001", "sub-003"])
    print(path.name, image.shape, f"{path.stat().st_size / 1e6:.1f} MB")

"""
Betas in three spaces
=====================

The single-trial betas exist in the subject's volume (``T1w``), on the
subject's own surfaces (``fsnative``) and in the 170,494 grayordinates of the
HCP space (``fsLR``). The rows are the same trials in all three. This example
reads one session in each space, compares V1 between the volume and the
surface, and then uses ``fsLR`` for what it is good at: comparing two people.
"""

# %%
# The same session in three spaces
# --------------------------------
# One method reads them all. Blank trials have no beta, so there are 720 rows.

import matplotlib.pyplot as plt
import numpy as np

from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
volume = sub.get_betas(1, roi=["V1v", "V1d"], zscore=True)
surface = sub.get_betas(1, roi=["V1v", "V1d"], space="fsnative", zscore=True)
cortex = sub.get_betas(1, space="fsLR", structure="cortex", zscore=True)
print("V1 in the volume    :", volume.shape)
print("V1 on the surface   :", surface.shape)
print("cortex in fsLR      :", cortex.shape)

# %%
# V1 in the volume and on the surface
# -----------------------------------
# The mean response of V1 to each trial should not depend on the space. The two
# are made from different volumes (2.0 mm and 1.25 mm), so they are not equal.

v1_volume = np.nanmean(volume, axis=1)
v1_surface = np.nanmean(surface, axis=1)
r = np.corrcoef(v1_volume, v1_surface)[0, 1]

fig, ax = plt.subplots(figsize=(4, 4))
ax.plot(v1_volume, v1_surface, ".", markersize=3)
ax.set_xlabel("V1 response, T1w volume (z)")
ax.set_ylabel("V1 response, fsnative surface (z)")
ax.set_title(f"sub-001 ses-01, 720 trials, r = {r:.3f}")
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

"""
Motion-energy features — pymoten filter bank
=============================================

Every video was run through a bank of motion-energy filters (``pymoten``).
Three banks are in the dataset; choose one with ``bank=``:

* ``"display"`` describes the video as it was seen, in degrees of visual angle.
  Use this one for new analyses. It exists for the forward videos.
* ``"source_16hz"`` and ``"source_32hz"`` are older and computed on the video
  file, without the geometry of the screen.

The features are log-compressed, with one value per video frame and filter.
"""

# %%
# The features of one video, and their mean over time.

from AOTaccess.stimulus_info_access import StimuliInfoAccess

stim = StimuliInfoAccess()

features = stim.read_motion_energy_features(1, direction="fw", bank="display")
summary = stim.read_motion_energy_summary(1, direction="fw", bank="display")
print("per frame :", features.shape, " (frames, filters)")
print("summary   :", summary.shape, " (filters)")

# %%
# What each filter is. Positions are in degrees from the fixation mark, y upwards.

bank = stim.read_moten_filter_info(bank="display")
filters = bank["filters"]
half_width, half_height = bank["dva_alignment"]["half_extents_deg"]
print("filters                :", len(filters))
print("frames per second      :", bank["meta"]["fps"])
print("spatial freq. (cyc/deg):", [round(f, 2) for f in bank["meta"]["spatial_frequencies_cpd"]])
print("temporal freq. (Hz)    :", bank["meta"]["temporal_frequencies_hz"])
print(f"extent of the video    : ±{half_width:.2f} by ±{half_height:.2f} deg")

# %%
# Where the filters sit in the visual field. Filters without a spatial frequency
# measure local luminance; they are left out here.

import matplotlib.pyplot as plt
import numpy as np

x = np.array([f["x_dva"] for f in filters])
y = np.array([f["y_dva"] for f in filters])
sf = np.array([f["sf_cpd"] for f in filters])
grating = sf > 0
print(f"{(~grating).sum()} luminance filters, {grating.sum()} with a spatial frequency")

fig, ax = plt.subplots(figsize=(5, 3.5))
points = ax.scatter(x[grating], y[grating], c=np.log2(sf[grating]),
                    s=4, cmap="viridis", alpha=0.6)
ax.set_xlabel("x (deg)")
ax.set_ylabel("y (deg)")
ax.set_aspect("equal")
ax.set_title("Filter centres, display bank")
fig.colorbar(points, ax=ax, fraction=0.04, label="log2 spatial frequency (cyc/deg)")
fig.tight_layout()

# %%
# Time courses of the filters with the strongest response to this video.

strongest = np.argsort(-summary)[:8]
seconds = np.arange(features.shape[0]) / bank["meta"]["fps"]

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(seconds, features[:, strongest])
ax.set_xlabel("time (s)")
ax.set_ylabel("motion energy (log)")
ax.set_title("Eight strongest filters, video 0001_fw")
fig.tight_layout()

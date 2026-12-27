"""
Online behavior — sensitivity with and without confidence
=========================================================

Online observers judged whether each clip ran forward or backward, and how sure
they were. The ``behavior_sdt`` annotation uses only the choices. The
``behavior_sdt_confidence`` annotation reads choice and confidence together as one
ordered answer, so clips that nearly everyone judges correctly still differ.

Both give a sensitivity and a criterion for each video with the same meaning, but
not the same numbers. This example compares them; in an analysis, use one or the
other.
"""

# %%
# One clip. ``evidence`` is how backward the clip looks when it is played that way:
# above 0 it looks backward, below 0 forward. The sensitivity ``dprime_conf`` is the
# distance between the two directions, and the criterion ``c_conf`` their mean
# (negative = bias toward "forward").

from AOTaccess.stimulus_info_access import StimuliInfoAccess

stim = StimuliInfoAccess()
source = stim.read_video_behavior_sdt_confidence(1)["source"]
print(f"evidence: forward {source['evidence_fw']:.2f}, reversed {source['evidence_bw']:.2f}")
print(f"d' = {source['dprime_conf']:.2f} ± {source['dprime_conf_sd']:.2f}, "
      f"c = {source['c_conf']:.2f} ± {source['c_conf_sd']:.2f}")

# %%
# The table has one row per video. Clips with ``at_ceiling`` have a ``dprime_conf``
# above 4.5. Observers agree on no order among them, so treat them as one group.

table = stim.read_behavior_sdt_confidence_table()
print(table.shape, "videos × columns;", table.at_ceiling.sum(), "videos at the ceiling")
print(table[["source_id", "dprime_conf", "c_conf", "at_ceiling"]].head(5).to_string(index=False))

# %%
# The trial table holds both versions. They belong to the video, so one row per
# video is enough.

from AOTaccess.subject import AOTSubject

trials = AOTSubject(1).trial_data(gaze=False)
videos = trials.dropna(subset=["video"]).drop_duplicates("video")
print(len(videos), "videos; correlation of the two d':",
      round(videos.online_dprime.corr(videos.online_dprime_conf), 2))

# %%
# Standard against confidence-based d'. Videos with a similar, high standard d' still
# differ along the vertical axis, up to the ceiling.

import matplotlib.pyplot as plt

ceiling = videos.online_dprime_conf > 4.5
fig, ax = plt.subplots(figsize=(5, 4.5))
for rows, color, label in ((videos[~ceiling], "C0", "below the ceiling"),
                           (videos[ceiling], "C1", "at the ceiling: one group")):
    ax.scatter(rows.online_dprime, rows.online_dprime_conf, s=5, alpha=0.4, color=color, label=label)
ax.axhline(0, color="k", linewidth=0.3)
ax.axvline(0, color="k", linewidth=0.3)
ax.set_xlabel("d′ from the choices")
ax.set_ylabel("d′ from choices and confidence")
ax.set_title(f"Online observers, {len(videos)} videos")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()

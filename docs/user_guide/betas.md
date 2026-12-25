# Betas in three spaces

GLMsingle estimates one response per trial and location, a *beta*. The betas of
the main task exist in three spaces, and
{class}`~AOTaccess.subject.AOTSubject` reads all of them with the same methods.

```python
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
sub.get_betas(1).shape                      # (720, 98137)   volume, the default
sub.get_betas(1, space="fsnative").shape    # (720, 302084)  the subject's own surfaces
sub.get_betas(1, space="fsLR").shape        # (720, 170494)  HCP grayordinates
```

| `space` | Locations | Use it for |
|---|---|---|
| `"T1w"` | voxels of the brain mask, at 2.0 or 1.25 mm | analyses in the subject's volume |
| `"fsnative"` | left, then right vertices of the subject's FreeSurfer surfaces | surface analyses within a subject |
| `"fsLR"` | 108,441 cortical vertices (59k mesh) and 62,053 subcortical voxels of 1.6 mm | comparing subjects, HCP tools |

In `fsLR`, column *i* is the same place in every subject and session. In the
other two spaces the number of columns differs between subjects.

The volume resolution is chosen with `AOTSubject(1, resolution="1p25mm")`. It
does not affect the other two spaces, which were made from the 1.25 mm volumes.

## Rows are trials

Row *i* is the trial whose `beta_index` is *i* in
{meth}`~AOTaccess.subject.AOTSubject.trial_table`. Trials are in the order of
presentation, and the order is the same in all three spaces. Blank trials have no
beta: a session has 840 trials and 720 betas.

```python
trials = sub.trial_info(ses=1)             # 840 rows
shown = trials[~trials.is_blank]           # 720 rows, one per row of the betas

cortex = sub.get_betas(1, space="fsLR", structure="cortex")
cortex[shown.direction == "fw"].shape      # (360, 108441)

shown[(shown.video == 973) & (shown.direction == "fw")]
#      ses  run  trial  video direction  rep  is_blank  trial_nr  beta_index
# 0      1    1      0  973.0        fw  0.0     False         2         0.0
# 346    1    5     10  973.0        fw  1.0     False        12       297.0
```

A subject saw every video four times, twice in each direction, all within one
session. The two viewings in the same direction are `rep` 0 and 1.

## One video or one run

| Method | Shape | Default |
|---|---|---|
| {meth}`~AOTaccess.subject.AOTSubject.get_betas` | `(720, n)` | `zscore=False` |
| {meth}`~AOTaccess.subject.AOTSubject.get_run_betas` | `(72, n)` | `zscore=True` |
| {meth}`~AOTaccess.subject.AOTSubject.get_video_betas` | `(2, n)`, or `(n,)` with `average_repeats=True` | `zscore=True` |

```python
sub.get_run_betas(1, 1, space="fsnative", hemi="L").shape                # (72, 151042)
sub.get_video_betas(973, "fw", space="fsLR", structure="cortex").shape   # (2, 108441)
```

Note that the default of `zscore` differs. The units mean the same in every
space:

- `zscore=False`: percent signal change.
- `zscore=True`: z-scored per location over the 720 trials of the session, also
  when you ask for one run or one video.

The z-score is taken over forward and reversed trials together, so the mean of
all forward trials of a session is minus the mean of all reversed trials. If the
two directions have to stay independent in your analysis, start from
`zscore=False`.

## Choosing locations

| Keyword | Spaces | Meaning |
|---|---|---|
| `roi`, `atlas` | all | one ROI, a list (their union) or `"all"`; see {doc}`rois_and_groupings` |
| `hemi` | `fsnative`, `fsLR` | `"L"` or `"R"` |
| `structure` | `fsLR` | `"cortex"`, `"subcortex"` or a name such as `"THALAMUS_LEFT"` |
| `mask` | all | your own boolean selection, one value per location |
| `nc_threshold` | `T1w` | keep voxels with at least this noise ceiling |

A keyword that does not fit the space raises a `ValueError`.

```python
sub.get_betas(1, roi="V1v").shape                                   # (720, 544)
sub.get_betas(1, space="fsnative", hemi="L", roi="V1v").shape       # (720, 1101)
sub.get_betas(1, space="fsLR", hemi="L", roi="V1v").shape           # (720, 368)
sub.get_betas(1, space="fsLR", structure="THALAMUS_LEFT").shape     # (720, 2515)

space = sub.grayordinates()      # the locations of fsLR data
space.structures[:3]             # ['CORTEX_LEFT', 'CORTEX_RIGHT', 'ACCUMBENS_LEFT']
space.select("cortex", "L").sum()                                   # 54216
```

In every space `roi` means the subject's own labels. So in `fsLR` too the columns
of an ROI differ between subjects; for the same columns in everyone pass the group
labels as a mask, as shown in {doc}`rois_and_groupings`.

The mean response of an ROI hardly depends on the surface you choose. Over the
trials of a session, `fsnative` and `fsLR` correlate with r = 0.998 (median over
the ROIs of `wang_2015` and the eight subjects). It is lower in V1 and in ROIs of a
few vertices, down to 0.92. The means are not equal, because a vertex does not stand
for the same area of cortex in the two meshes. Weighting each location, in both
spaces, by the area it stands for removes most of the difference.

## NaN means no data, zero is data

A location without data is NaN in all trials of the session. In session 1 of
sub-001 that is 112 of the voxels, 418 of the vertices and 921 of the
grayordinates. A mean over trials is then NaN for that location and correct for
the others. For a mean over locations, such as an ROI, use `np.nanmean`, or drop
these columns:

```python
import numpy as np

betas = sub.get_betas(1, space="fsLR")
has_data = np.isfinite(betas[0])
(~has_data).sum()                # 921
```

In `fsLR` about 860 to 2,400 cortical locations have no data, depending on the
session. About 640 to 680 of them are in the Glasser ROIs of the hippocampus,
`L_H_ROI` and `R_H_ROI`, which are almost completely NaN; use
`structure="HIPPOCAMPUS_LEFT"` instead. In some sessions much of the temporal poles
is missing too. In visual areas there are few or none.

No brain mask is applied outside `T1w`. The `fsnative` vertices include the
medial wall, whose values are not cortex; FreeSurfer's `label/?h.cortex.label`
tells the two apart. In `fsLR` the medial wall is left out.

## Extreme values

Percent signal change divides by the mean signal. Where there is almost none, as
next to air, a single trial can reach thousands of percent. Every session has such
locations: typically 40 of the 280,000 cortical vertices in `fsnative`, and in
`fsLR` 9 in cortex and 40 in subcortex, but in a few sessions up to 1,200. The ROIs
of `wang_2015` hardly have any. Elsewhere one of them can dominate the mean of an
ROI, most often in the temporal poles and orbitofrontal cortex. They stand out by
their spread over trials, which is about 1 for most locations:

```python
v1 = sub.get_betas(5, space="fsnative", roi="L_V1_ROI", atlas="glasser_2016")
spread = v1.std(axis=0)
(spread > 20).sum()              # 14
clean = v1[:, spread < 20]       # also drops locations without data
```

## Writing results back

Pass the same selection to the writer as to the reader:

```python
mean = betas.mean(axis=0)
sub.to_cifti(mean, "mean.dscalar.nii", names=["mean beta"])

v1 = sub.get_betas(1, space="fsnative", roi="V1v").mean(axis=0)
sub.to_gifti(v1, "v1_left.func.gii", hemi="L", roi="V1v")

sub.to_nifti(sub.get_betas(1, roi="V1v").mean(axis=0), "v1.nii.gz", roi="V1v")
```

| Method | Input | File covers | Elsewhere |
|---|---|---|---|
| {meth}`~AOTaccess.subject.AOTSubject.to_nifti` | `T1w` | the volume | 0 |
| {meth}`~AOTaccess.subject.AOTSubject.to_gifti` | `fsnative` or `fsLR` | one hemisphere, full mesh | NaN |
| {meth}`~AOTaccess.subject.AOTSubject.to_cifti` | `fsLR` | all 170,494 grayordinates | NaN |

To plot `fsLR` cortex on a surface,
{meth}`~AOTaccess.grayordinates.Grayordinates.to_mesh` puts the medial wall back:

```python
space.to_mesh(mean, "L").shape   # (59292,)
```

## Reading a few trials

The `fsnative` and `fsLR` files are not compressed, so a small selection reads
only that part of the file. The classes behind `AOTSubject` take trial numbers:

```python
from AOTaccess.cifti_access import CiftiAccess
from AOTaccess.surface_beta_access import SurfaceBetaAccess

CiftiAccess().read_betas(1, 1, trials=[0, 297]).shape            # (2, 170494)
SurfaceBetaAccess().read_betas(1, 1, "L", trials=[0, 297]).shape  # (151042, 2)
```

The second returns vertices first, as its files do. The volume files are
compressed: every call unpacks a session, which takes seconds. For many videos,
read the session once and index it with `beta_index`.

A complete example is in the gallery:
{doc}`../auto_examples/plot_13_betas_three_spaces`.

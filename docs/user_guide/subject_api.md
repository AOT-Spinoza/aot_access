# `AOTSubject` — the primary access object

{class}`~AOTaccess.subject.AOTSubject` is one subject. It gives betas, masks,
trials, behaviour and gaze without repeating the subject number in every call,
and it is the way in for most analyses.

## Construction

```python
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)                          # 2 mm volumes, final GLMsingle model
sub = AOTSubject("sub-001", resolution="1p25mm")

sub = AOTSubject(1, default_mask="ncsnr")    # all voxels with data, also outside cortex
sub = AOTSubject(1, default_mask="cortex")   # cortex, not dilated
```

`default_mask` chooses the voxels the object works with in the volume. The
default is FreeSurfer's cortex, slightly dilated; see
{doc}`brain_mask_and_flat_voxels`. Pass `config=Config(...)` to read a copy of
the dataset in another place.

## What it offers

| Method | Returns |
|---|---|
| **What exists** | |
| {meth}`~AOTaccess.subject.AOTSubject.sessions`, {meth}`~AOTaccess.subject.AOTSubject.runs`, {meth}`~AOTaccess.subject.AOTSubject.videos` | lists of sessions, runs of a session, videos |
| {meth}`~AOTaccess.subject.AOTSubject.sessions_for_video` | where a video was shown |
| {meth}`~AOTaccess.subject.AOTSubject.get_available_rois` | ROI names |
| **Trials** | |
| {meth}`~AOTaccess.subject.AOTSubject.trial_table`, {meth}`~AOTaccess.subject.AOTSubject.trial_info` | one row per trial; the second for one session or run |
| {meth}`~AOTaccess.subject.AOTSubject.trial_data` | the same with gaze, memory and online ratings; see {doc}`behavior_and_gaze` |
| **Responses**, see {doc}`betas` | |
| {meth}`~AOTaccess.subject.AOTSubject.get_betas` | `(720, n)`: all trials of a session |
| {meth}`~AOTaccess.subject.AOTSubject.get_run_betas` | `(72, n)`: one run |
| {meth}`~AOTaccess.subject.AOTSubject.get_video_betas` | `(2, n)`: the two viewings of a video |
| {meth}`~AOTaccess.subject.AOTSubject.get_noise_ceiling` | `(n,)`: noise ceiling of a session, a fraction; volume only |
| {meth}`~AOTaccess.subject.AOTSubject.to_torch_dataset` | a PyTorch dataset of betas and features |
| **Locations** | |
| {meth}`~AOTaccess.subject.AOTSubject.get_brain_mask`, {meth}`~AOTaccess.subject.AOTSubject.get_gray_matter_mask`, {meth}`~AOTaccess.subject.AOTSubject.get_glmsingle_ncsnr_mask` | 3-D masks |
| {meth}`~AOTaccess.subject.AOTSubject.get_roi_mask` | 3-D mask of an ROI, several ROIs or an atlas |
| {meth}`~AOTaccess.subject.AOTSubject.get_voxel_coordinates` | `(n, 3)`: position of each voxel in mm |
| {meth}`~AOTaccess.subject.AOTSubject.grayordinates` | the locations of `fsLR` data |
| **Gaze** | |
| {meth}`~AOTaccess.subject.AOTSubject.get_trial_gaze`, {meth}`~AOTaccess.subject.AOTSubject.get_video_gaze`, {meth}`~AOTaccess.subject.AOTSubject.get_video_gaze_array` | samples of a trial, of a video, or per video frame |
| **Heart and breathing**, see {doc}`physio` | |
| {meth}`~AOTaccess.subject.AOTSubject.get_cardiac_phase` | place in the heart cycle at the start of each trial, or at any time |
| {meth}`~AOTaccess.subject.AOTSubject.get_trial_physio` | pulse, belt and heartbeats around a trial |
| {meth}`~AOTaccess.subject.AOTSubject.get_nuisance_regressors` | regressors for the BOLD images of a run |
| **Writing files** | |
| {meth}`~AOTaccess.subject.AOTSubject.to_nifti`, {meth}`~AOTaccess.subject.AOTSubject.to_gifti`, {meth}`~AOTaccess.subject.AOTSubject.to_cifti` | images of your results |

## Choosing voxels

In the volume, `get_betas`, `get_video_betas`, `get_run_betas`,
`get_noise_ceiling`, `get_voxel_coordinates` and `to_nifti` take the same
selection and return the voxels in the same order:

- **nothing**: the whole brain mask.
- **`roi=`**: a name, a list of names or `"all"`, from the atlas in `atlas=`.
- **`mask=`**: your own boolean array, 3-D or with one value per voxel of the
  brain mask. It may not contain NaN.

Give one of them, not both. Either is limited to the brain mask. A selection that
leaves nothing raises a `ValueError`, and an ROI without voxels an `EmptyROIError`.

```python
sub = AOTSubject(1)
sub.get_betas(1, roi="V1v").shape                      # (720, 544)
sub.get_noise_ceiling(1, roi="V1v").shape              # (544,)
sub.get_betas(1, roi="V1v", nc_threshold=0.2).shape    # (720, 255)
```

## The trial table

```python
table = sub.trial_table()
table.shape                    # (10080, 9)
table.head(3)
#    ses  run  trial   video direction  rep  is_blank  trial_nr  beta_index
# 0    1    1      0   973.0        fw  0.0     False         2         0.0
# 1    1    1      1   755.0        rv  0.0     False         3         1.0
# 2    1    1      2  1078.0        fw  0.0     False         4         2.0
```

| Column | Meaning |
|---|---|
| `ses`, `run` | session and run |
| `trial` | place among the 84 events of the run, from 0; `get_trial_gaze` takes this number |
| `video`, `direction` | what was shown; missing for blanks |
| `rep` | first (0) or second (1) viewing of this video in this direction |
| `is_blank` | 12 of the 84 events of a run show no video |
| `trial_nr` | the trial number in `events.tsv` and in the gaze samples, 2 to 85; for `get_trial_gaze` add `by="trial_nr"` |
| `beta_index` | row in the betas of the session; missing for blanks |

You get a copy, so adding columns is safe.

## Several subjects

{class}`~AOTaccess.group.AOTGroup` calls the same methods for a list of subjects
and returns a dictionary:

```python
from AOTaccess.group import AOTGroup

group = AOTGroup([1, 3])
betas = group.get_betas(1, space="fsLR", structure="cortex", hemi="L")
{s: b.shape for s, b in betas.items()}     # {1: (720, 54216), 3: (720, 54216)}
```

In `fsLR` the columns are the same places in everyone, unless you choose them with
`roi=`, which takes each subject's own labels. The rows are not the same
trials: every subject saw the videos in another order. To compare subjects trial
by trial go through the trial table or `get_video_betas`. Here the latter
averages the two viewings by default, while `AOTSubject.get_video_betas` returns
both.

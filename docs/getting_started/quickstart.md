# Quickstart

Choose a subject, read the responses of V1v in one session, and write a map:

```python
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
betas = sub.get_betas(1, roi="V1v")          # (720, 544): trials, voxels
sub.to_nifti(betas.mean(axis=0), "v1v_mean.nii.gz", roi="V1v")
```

Which trial is which row? `beta_index` in the trial table says so:

```python
trials = sub.trial_info(ses=1)
shown = trials[~trials.is_blank]             # 720 rows, in the order of the betas
forward = betas[(shown.direction == "fw").to_numpy()]    # (360, 544)
```

The same responses exist on the subject's surfaces and in HCP grayordinates:

```python
sub.get_betas(1, space="fsnative", roi="V1v").shape       # (720, 2102)
sub.get_betas(1, space="fsLR", structure="cortex").shape  # (720, 108441)
```

One video, or one run:

```python
sub.get_video_betas(973, "fw", roi="V1v").shape           # (2, 544): two viewings
sub.get_run_betas(1, 1, roi="V1v").shape                  # (72, 544)
```

These two are z-scored by default, `get_betas` is not; see
{doc}`../user_guide/betas`.

What does the dataset hold?

```python
from AOTaccess import discovery

discovery.subjects()        # [1, 2, 3, 4, 5, 6, 7, 8]
discovery.sessions(1)       # [1, 2, ..., 12, 'fLocDur']
discovery.atlases()         # ['wang_2015', 'glasser_2016', ...]
discovery.localizers()      # ['floc', 'prf', 'time']
```

Next:

- {doc}`dataset_at_a_glance`
- {doc}`../user_guide/subject_api`
- {doc}`../user_guide/betas`
- {doc}`../auto_examples/index`

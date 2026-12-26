# Heart rate and breathing

During every scan the scanner recorded the pulse at a fingertip and a belt around the
chest. `derivatives/physio` holds these recordings on the clock of the images, the time
of every heartbeat and breath, and a table with the state of heart and breathing for
every video trial. {class}`~AOTaccess.physio_access.PhysioAccess` reads it.

```python
from AOTaccess.physio_access import PhysioAccess
physio = PhysioAccess()

physio.sessions(1)                 # video sessions with a recording
physio.runs(1, 7)                  # their runs
physio.trials(1, 7, 2)             # one row per trial of a run
physio.read_recording(1, 7, 2)     # t_scan, pulse, belt, volume
physio.read_beats(1, 7, 2)         # every heartbeat
physio.read_breaths(1, 7, 2)       # every breath
```

From {class}`~AOTaccess.subject.AOTSubject` the same object is `subject.physio`, with
shortcuts `get_cardiac_phase`, `get_trial_physio` and `get_nuisance_regressors`.

## Time

Every time is `t_scan`: seconds from the first volume of the experiment, as in the
eye-tracking tables.

| Images | First image at |
|---|---|
| `rec-nordicstc`, `rec-nonnordicstc`, and all of `aot_prep` (0.9 s per image) | `t_scan` = 0 |
| `rec-original`, `rec-nordic` (1.6 s per volume) | `t_scan` = -4.8 s: three volumes come first |

Recordings start 30 s before `t_scan` 0.

## The heart at the start of a video

```python
from AOTaccess.subject import AOTSubject
subject = AOTSubject(1)

trials = subject.trial_info(ses=7, run=2)
trials["cardiac_phase"] = subject.get_cardiac_phase(ses=7, run=2)   # same order
```

The phase is 0 at the steepest rise of the pulse *at the finger*, 2 pi at the next one,
and linear in between. The pulse reaches the finger some time after the heart
contracts, and how long that takes differs between people. So use sine and cosine of
the phase as two predictors, fit them per participant, and do not compare phases
between participants.

```{admonition} Two recording units
:class: warning
One of the two units with which the scanner recorded (`unit496`) writes every heartbeat
about 0.25 s later than the other (`unit500`), a fifth to a third of a heart cycle.
Most participants have sessions with both. `cardiac_phase` and
`get_cardiac_phase` take this out. With `aligned=False` they give the phase as logged,
like the column `cardiac_phase_rad`; never pool that over the two units. The column
`pulse_unit` of both tables names the unit. The times in `read_beats` are as logged. The
breathing belt is hardly late.
```

The table of {meth}`~AOTaccess.physio_access.PhysioAccess.read_trial_index` has the
keys of the trial table, so its columns can be added to gaze and behaviour:

```python
heart = physio.read_trial_index().query("sub == 1")
heart = heart[["ses", "run", "trial", "cardiac_phase_aligned_rad", "heart_rate_20s_per_min"]]
data = subject.trial_data().merge(heart, on=["ses", "run", "trial"], validate="one_to_one")
```

For any other moment give the times: `physio.cardiac_phase(1, 7, 2, times)`. The same
goes for `respiratory_phase` (0 at the start of breathing in, pi at the start of
breathing out) and `heart_rate`.

`subject.get_trial_physio(7, 2, trial=0, pad=(2, 2))` returns the recording and the
beats around one video, with `t` in seconds from its start.

## Variability of the heart rate

```python
physio.heart_rate_variability(1, 7, 2, [(10, 40), (40, 70)])
```

gives RMSSD, SDNN and the mean heart rate for any windows. A window needs good
intervals in 80 percent of its time and at least ten changes from one interval to the
next (`min_coverage`, `min_differences`); otherwise its values are NaN.

One trial lasts 3.6 s and holds only one to a handful of such changes. The trial table has
that measure (`rmssd_trial_ms`), but a single value says little about the participant
at that moment; use it in averages over many trials. For the state before a video use
`rmssd_20s_ms`, which covers the 20 s before it and is shared by neighbouring trials.
Use either only where `variability_usable` is True: there the pulse was good, and inexact
timing of the beats alone would give an RMSSD of at most 15 ms.

## Nuisance regressors

```python
noise = subject.get_nuisance_regressors(ses=7, run=2, gaps="mark")   # DataFrame
```

One row per image, one column per regressor, ready to go into a model of the BOLD
signal:

- **RETROICOR** (Glover et al. 2000): sines and cosines of the cardiac and the breathing
  phase at the moment the slice was taken. `cardiac_order` and `respiratory_order` set
  the number of harmonics.
- **Heart rate** convolved with the cardiac response (Chang et al. 2009).
- **Breathing volume per time** convolved with the respiration response (Birn et al.
  2008).

`grid` says which images the rows belong to.

| `grid` | Images | Rows |
|---|---|---|
| `"bold"` (default) | the 0.9 s series: `aot_prep`, `rec-nordicstc`, `rec-nonnordicstc` | 370 (pRF: 340) |
| `"volumes"` | `rec-original`, `rec-nordic`, from the *fourth* volume of the file on | 208 (pRF: 191) |

```{admonition} Do not take the cardiac phase at the 0.9 s images yourself
:class: warning
Every slice was taken once per 1.6 s. The heart beats faster than that, so a voxel shows
a slow alias of the pulse, and the 0.9 s images hold that alias, drawn through the
volumes with a spline. Sines and cosines of the phase at the 0.9 s images do not fit
it. `grid="bold"` takes the phase at each volume and then draws the same spline.
```

`slice_time` is the moment of the slice within its volume (`SliceTiming` in the
`rec-original` sidecar). Loop over it when you model images in which slices are still
slices. In `aot_prep` a voxel mixes neighbouring slices, and one value for all voxels
still catches most of the effect.

## Gaps

Nothing is filled in silently. A phase is NaN where the beats or the breath around it
are not good. A slow regressor is NaN where less than 80 percent of its response's
weight falls on measured values (`min_known`); what is left counts as the run's mean.

A regression cannot take NaN. `gaps="mark"` puts 0 in those rows and adds a column per
part, such as `cardiac_missing`, that is 1 there. Put these columns in the model as
well, and drop those that are 0 throughout. In a run without a usable pulse
`cardiac_missing` is 1 throughout; leave the cardiac part out then.

## Quality, and runs without a recording

`physio.read_qc()` has one row per planned run: `log_present`, the verdicts
`pulse_usable`, `variability_usable` and `belt_usable`, and `reason` in words. Reading a
run that was not recorded raises {class}`~AOTaccess.errors.DataNotFoundError`.

The README in the dataset explains how beats and breaths were found and judged, and
`trials.json` and `qc_runs.json` explain every column.

## Localizers

```python
physio.read_beats(1, "pRF", 1)
physio.read_beats(1, "fLocDur", 1, task="fLoc")    # this session holds two tasks
```

There is no trial table for the localizers.

## References

- Birn RM, Smith MA, Jones TB, Bandettini PA (2008). *NeuroImage* 40, 644-654.
- Chang C, Cunningham JP, Glover GH (2009). *NeuroImage* 44, 857-869.
- Glover GH, Li TQ, Ress D (2000). *Magnetic Resonance in Medicine* 44, 162-167.

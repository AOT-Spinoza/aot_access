# Behaviour and gaze per trial

{meth}`~AOTaccess.subject.AOTSubject.trial_data` returns one row per trial with
what is known about it: which clip was shown, where the subject looked, whether
the video was recognised afterwards, and how online observers judged the clip.

```python
from AOTaccess.subject import AOTSubject

sub = AOTSubject(3)
data = sub.trial_data()
data.shape                                  # (10080, 27)
data.loc[0, ["video", "direction", "gaze_valid_frac", "online_accuracy"]].tolist()
# [547.0, 'rv', 1.0, 0.25]
```

The first nine columns are those of
{meth}`~AOTaccess.subject.AOTSubject.trial_table`. `beta_index` among them is the
trial's row in the betas of its session (see {doc}`betas`), so a behavioural
selection carries over to the responses:

```python
ses = data[(data.ses == 1) & ~data.is_blank]
betas = sub.get_betas(1, space="fsLR", structure="cortex")

steady = ses[ses.gaze_included & (ses.gaze_dispersion_deg < 0.2)]
betas[steady.beta_index.astype(int)].shape  # (552, 108441)
```

## Columns

| Column | Meaning |
|---|---|
| `gaze_included` | the run passed the eye-tracking quality control |
| `gaze_n_samples` | gaze samples during the movie, at 1000 Hz |
| `gaze_valid_frac` | fraction of them that are valid |
| `gaze_blink_samples` | how many of them fall in a blink, so milliseconds and not a number of blinks |
| `gaze_median_x_deg`, `gaze_median_y_deg` | median gaze from the fixation mark, in degrees, right and up positive |
| `gaze_dispersion_deg` | spread of gaze in degrees: root of the summed variances of x and y |
| `gaze_median_pupil` | median pupil area in EyeLink units |
| `mem_tested` | a picture of the video was in the memory task of the session |
| `mem_correct` | the subject recognised it |
| `mem_rt` | seconds from picture to key press |
| `online_accuracy` | fraction of online observers who named the direction of this clip |
| `online_confidence` | their mean confidence, 1 to 5 |
| `online_rt` | their mean response time in seconds |
| `online_dprime` | how well observers told the forward from the reversed video |
| `online_criterion` | their bias; negative means towards "forward" |
| `online_dprime_conf`, `online_criterion_conf` | the same two from choice and confidence together; other numbers, not to be mixed with the two above |

Values that do not apply are missing. For blank trials that is all of `mem_` and
`online_`; gaze exists for blanks too. If a part of the dataset is absent from
your copy, its columns are there but empty, and a warning says so.

## The memory task

After the movie runs of every session the subject saw still pictures and pressed
a key for each. Half of the pictures came from videos of that session. A video
is shown four times and tested once, so four rows share one outcome. In the first
ten sessions of sub-001 and the first six of sub-002 only half of the videos were
tested; everywhere else all were.

```{warning}
**The meaning of the two keys is inferred, not documented.** The API reads `j` as
"shown today" and `k` as "not shown". The dataset holds no instructions or code
for this task. The answers fit only this reading: subjects pressed `j` for 85 % of
the pictures from the session and for 6 % of the others, and the difference has
the same sign in all 96 sessions.
```

Every video in the trial table was shown, so `mem_correct` separates hits from
misses. The false alarms are in the task itself:

```python
from AOTaccess.memoryscore_access import MemoryScoreAccess

task = MemoryScoreAccess().read_memory_trials(3, 1)     # one row per picture
task.shape                                              # (360, 9)
task.groupby("shown").correct.mean().round(3).tolist()  # [0.994, 0.967]
```

## The online observers

The `online_` columns do not come from the subject. Other people judged online
whether a clip ran forward or backward. Accuracy, confidence and response time
belong to the clip in the direction shown, and average all observers.
The other four belong to the video, are the same for its forward and reversed
trials, and use only the observers who passed a quality screen.

There are two versions of sensitivity and bias, with the same meaning and sign:

- `online_dprime` and `online_criterion` use only the choice, forward or backward.
- `online_dprime_conf` and `online_criterion_conf` also use how sure the observers
  were, from 1 to 5. Videos that nearly everyone judges correctly still differ in
  these.

Over videos they correlate 0.93 (sensitivity) and 0.88 (bias), but they are not the
same numbers. Use one version in an analysis and never average them.

```{warning}
**An `online_dprime_conf` above 4.5 is at the ceiling.** Observers agree on no order
among these videos (237 of all 2179), so treat them as one group. Just below 4.5 the
distances between videos depend on the model: use ranks or a few groups there.
```

`online_dprime_conf` and `online_criterion_conf` are themselves correlated over
videos (0.75), so put both in one regression. Repeat it with `sureness` added, which
is explained below.

The file of a clip has what is behind these values:

```python
from AOTaccess.stimulus_info_access import StimuliInfoAccess

stim = StimuliInfoAccess()
clip = stim.read_video_behavior_sdt_confidence(1, "rv")
clip["render"]["evidence"]           # 0.5473: played in reverse (rv), it looks backward
clip["source"]["evidence_bw"]        # 0.5473: the same number, bw stands for rv
clip["source"]["evidence_fw"]        # -1.087: played forward, it looks forward
clip["source"]["dprime_conf"]        # 1.6343, evidence_bw - evidence_fw
clip["source"]["c_conf"]             # -0.2698, (evidence_bw + evidence_fw) / 2
clip["conventions"]["sureness"]      # every field is explained in the file

table = stim.read_behavior_sdt_confidence_table()       # one row per video
table.shape                                             # (2179, 18)
table.at_ceiling.sum()                                  # 237
```

`evidence` is how backward the clip looks when it is played that way: above 0 it
looks backward, below 0 forward. The unit is the standard deviation of the evidence
in one view. `sureness` is how sure people are about the clip whichever way it is
played, beyond what the two evidences say: above 0 is surer than expected.

Apart from the counts and `mean_confidence`, these are model estimates: the less the
answers say about a clip, the more its values are pulled towards those of the other
clips. Values with `_sd` are their posterior standard deviations, which are somewhat too
small near the ceiling.

## Gaze samples

The table holds summaries. The samples are read per trial or per video:

```python
gaze = sub.get_trial_gaze(ses=1, run=1, trial=0)     # the column `trial`, 0 to 83
gaze.shape                                           # (2499, 8)
gaze.columns.tolist()
# ['t', 'x', 'y', 'pupil_interp', 'valid', 'blink', 'saccade', 'frame']

frames = sub.get_video_gaze_array(547, "rv")         # median position per video frame
frames.shape                                         # (2, 60, 2): viewing, frame, x and y
```

```{warning}
The trial table has two numbers. `trial` counts the 84 events of a run from 0,
blanks included, and is the one to pass. `trial_nr` is the number in `events.tsv`,
two higher; with it, add `by="trial_nr"`. Without that you get the gaze of another
trial, usually without an error.
```

**The origin is the fixation mark, not the centre of the screen.** The movie was
drawn below the screen centre, and the mark sat in the middle of the movie. Zero
degrees is therefore the centre of the clip, which spans ±5.70 by ±4.01 degrees.
`units="video"` gives positions from 0 to 1 within the clip and `units="px"`
screen pixels.

**Use valid samples only.** During a blink, or when the gaze is outside the
display, `valid` is 0 but `x` and `y` are often still numbers. Select
`gaze[gaze.valid == 1]`. `get_video_gaze_array` does so itself: a frame without a
valid sample is NaN.

**Row *i* belongs to viewing *i*.** The first axis of `get_video_gaze_array` is
the same as in `get_video_betas`. A viewing without eye tracking is NaN.
{meth}`~AOTaccess.subject.AOTSubject.get_video_gaze` returns a list in which such
a viewing is absent, so pair by `gaze.attrs["rep"]` and not by position.

## What to keep in mind

- Select `gaze_included` before using gaze. 938 of the 959 runs passed the
  quality control; the others are given too.
- One run has no eye tracking: sub-006, session 9, run 2.
- The recordings hold no calibration check. The median gaze of four subjects lies
  1 to 2.5 degrees from the mark, farthest for sub-005 and sub-006 (2.4 and 2.5),
  which may be an error of the eye tracker. The spread of gaze is safer to
  interpret than its position.
- For the published gaze filters, use `get_trial_gaze(..., apply_filters=True)`.
  The columns of the table do not have them applied.

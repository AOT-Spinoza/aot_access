# Dataset at a glance

Eight people watched short videos in a 7T scanner. Every video was played both
forward and backward: the "arrow of time".

## Main task

| | |
|---|---|
| Subjects | 8 |
| Sessions per subject | 12 (`ses-01` to `ses-12`) |
| Runs per session | 10 |
| Events per run | 84: 72 videos of 2.5 s and 12 blanks |
| Videos per subject | 2,160, of which 180 in each session |
| Viewings of a video | 4: twice forward (`fw`) and twice reversed (`rv`), all in one session |
| Videos seen by all subjects | 2,032, in a different order for each |

During the runs subjects watched; they gave no answers about the videos. After
the runs of each session they did a short memory task on still pictures. The
direction judgements in the dataset come from other people, who saw the videos
online. See {doc}`../user_guide/behavior_and_gaze`.

## What was measured

- BOLD responses at 7T, as single-trial betas in three spaces:
  {doc}`../user_guide/betas`
- gaze and pupil in the main task: {doc}`../user_guide/behavior_and_gaze`
- pulse and breathing during the scans: {doc}`../user_guide/physio`
- pRF mapping (`ses-pRF`), and a category localizer together with an
  event-duration mapper (`ses-fLocDur`): {doc}`../user_guide/localizers`
- anatomy at 3T and quantitative anatomy at 7T: {doc}`../user_guide/anatomy_7t`

For the videos there are motion energy, text descriptions with embeddings, and
detections of objects, actions and body posture, read by
{class}`~AOTaccess.stimulus_info_access.StimuliInfoAccess`.

## Citation

```{admonition} Authoring TODO
:class: note
Add the dataset citation (DOI / paper) once available.
```

# aot_access
API for accessing the AOT data

## Read eye-tracking data per trial

`EyetrackingAccess` reads `derivatives/eyetracking`: 1000 Hz EyeLink samples for
the 959 released AOT runs, with the trial structure resolved (phases, onsets on
three clocks) and visual angle measured from the fixation mark.

```python
from AOTaccess.aot_access import AOTAccess

subject = AOTAccess().subject(3)

gaze = subject.get_trial_gaze(ses=4, run=3, trial=0)          # deg, t in s from movie onset
same = subject.get_trial_gaze(4, 3, 2, by="trial_nr")         # raw events.tsv trial number
viewings = subject.get_video_gaze(video=649, direction="fw")  # both repetitions
by_frame = subject.get_video_gaze_array(649, "fw")            # (n_rep, 60, 2)

eye = subject.eyetracking
eye.read_qc()                               # per-run valid fraction, inclusion, clock QC
eye.read_run_events(4, 3, kind="blink")     # EyeLink events
```

`trial` is the 0-based movie-event index — the `trial` column of
`AOTSubject.trial_table()`. Gaze units are `deg` (default, fixation origin, y up;
the clip spans ±5.698 × ±4.007°), `px`, or `video` (0–1 inside the clip). A run is
included in analyses when at least half its samples survive the published gaze
filters; see `qc_runs.tsv` and the store README for details.

## Read heart rate and breathing

`PhysioAccess` reads `derivatives/physio`: finger pulse and breathing belt of every
recorded run on the clock of the images, the time of each heartbeat and breath, and
for each video where in the heart cycle and in the breath it started.

```python
from AOTaccess.aot_access import AOTAccess

subject = AOTAccess().subject(1)

phase = subject.get_cardiac_phase(ses=7, run=2)               # rad, one value per trial
recording, beats = subject.get_trial_physio(7, 2, trial=0)    # around one video
noise = subject.get_nuisance_regressors(7, 2, gaps="mark")    # one row per 0.9 s image

physio = subject.physio
physio.trials(1, 7, 2)                                        # all measures per trial
physio.heart_rate_variability(1, 7, 2, [(10, 40), (40, 70)])  # any windows, in s
physio.read_qc()                                              # quality of every run
```

Phase 0 is the steepest rise of the pulse at the finger, not the R wave. Two recording
units were used, and one writes every heartbeat 0.25 s later; the phase takes this out
unless you say `aligned=False`. Where a beat or breath cannot be trusted the result is
NaN. See `docs/user_guide/physio.md`.

## Read native-surface single-trial beta weights

`SurfaceBetaAccess` reads the shared 1.25 mm GLMsingle TYPE-D surface-beta
store without modifying it. Session data are raw (not session-z-scored), in
FreeSurfer native vertex order, with all 720 trials including both video
directions. Missing values are NaN; measured zero is retained.

```python
from AOTaccess.surface_beta_access import SurfaceBetaAccess

surface = SurfaceBetaAccess()  # or root_dir='/path/to/store'
betas = surface.read_betas(3, 1, 'lh')  # shape: native vertices x 720
trials = surface.read_trials(3, 1)       # one row per beta frame
manifest = surface.read_manifest(3, 1)
```

The default reader verifies all session product sizes and SHA-256 checksums.
For repeated trusted reads, `SurfaceBetaAccess(verify=False)` avoids rehashing;
it still checks that the session manifest and files exist. `as_proxy=True`
returns a nibabel proxy with shape `(vertices, 1, 1, 720)` for partial reads.
A session without a manifest is incomplete. See the shared store README for the
actual FreeSurfer depth samples and strict validity policy; the MGH affine is
not a representation of surface geometry.

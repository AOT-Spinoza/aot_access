# AOTaccess

A read-only Python API for the AOT ("Arrow of Time") 7T fMRI dataset: eight
people watched 2,160 short videos each, forward and backward. The package finds
the files, reads them and gives the trials the same order everywhere.

```bash
pip install -e .
```

```python
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
trials = sub.trial_table()                                # one row per trial

# single-trial betas of session 1: 720 trials x locations
volume = sub.get_betas(1, roi="V1v")                      # the subject's volume
surface = sub.get_betas(1, space="fsnative", roi="V1v")   # the subject's surfaces
cifti = sub.get_betas(1, space="fsLR")                    # HCP grayordinates

sub.to_cifti(cifti.mean(axis=0), "mean.dscalar.nii")      # results back to a file
```

Row *i* of the betas is the trial with `beta_index == i` in its session.

```python
# gaze, in degrees from the fixation mark and seconds from the start of the movie
gaze = sub.get_trial_gaze(ses=4, run=3, trial=0)   # `trial` of trial_table()
viewings = sub.get_video_gaze(547, "rv")           # one table per viewing
frames = sub.get_video_gaze_array(547, "rv")       # 2 viewings x 60 frames x 2
```

```python
# heart and breathing; NaN where the pulse or the belt cannot be trusted
phase = sub.get_cardiac_phase(ses=7, run=2)                    # rad at the start of each trial
noise = sub.get_nuisance_regressors(ses=7, run=2, gaps="mark") # one row per 0.9 s image
```

Also in the package: ROIs, localizers (categories, durations, pRF), gaze and
memory per trial (`sub.trial_data()`), 3T and 7T anatomy, FreeSurfer surfaces, and
features of the videos.

## Data

On the lab's cluster the paths are set. For a copy of the dataset pass its root:

```python
from AOTaccess.config import Config

sub = AOTSubject(1, config=Config(root_dir="/path/to/dataset"))
```

## Documentation

The guide is in `docs/`; start with `docs/getting_started/quickstart.md`. To build
the site:

```bash
pip install -e ".[docs]"
cd docs && sphinx-build -b html . _build/html
```

## For maintainers

```bash
pytest -m "not cluster"          # tests that need no data
python -m AOTaccess.coverage     # is the dataset complete?
aot-release audit                # what may be published?
```

See `docs/reference/maintenance.md`.

## License

See `LICENSE`.

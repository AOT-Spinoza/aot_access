# Configuration and paths

Every part of the dataset, a *store*, has a name. One object,
{class}`~AOTaccess.config.Config`, turns these names into folders, and all
classes of the package use it.

```python
from AOTaccess.config import Config

cfg = Config()
cfg.path("glmsingle")     # .../derivatives/glmsingle
cfg.path("roi")           # .../derivatives/roi
```

## Pointing at your data

**On the cluster** the packaged `AOTaccess/settings.yml` works as it is.

**A copy of the dataset** with the original folder structure needs only its root:

```python
cfg = Config(root_dir="/scratch/me/aot_copy")
cfg.path("localizers")    # /scratch/me/aot_copy/derivatives/localizers
```

**Another folder structure** needs a settings file of your own, with the same
keys. Name it in the environment variable `AOT_SETTINGS`, or pass it as
`Config(settings_path="/path/to/my_settings.yml")`.

A copy need not be complete. What it lacks raises
{class}`~AOTaccess.errors.DataNotFoundError` when you ask for it.

## The stores

| Key | Folder under the dataset root | Content |
|---|---|---|
| `dataset` | `.` | the root itself |
| `bids` | `bids/aot` | raw data and `events.tsv` |
| `preproced` | `derivatives/aot_prep` | preprocessed BOLD |
| `glmsingle` | `derivatives/glmsingle` | single-trial betas in all spaces |
| `localizers` | `derivatives/localizers` | category, duration and pRF mapping |
| `roi` | `derivatives/roi` | ROI library |
| `eyetracking` | `derivatives/eyetracking` | gaze per trial |
| `physio` | `derivatives/physio` | pulse and breathing during the scans |
| `anatomy`, `anatomy_7t` | `derivatives/anat-3T`, `derivatives/anat-7T` | anatomical images |
| `transforms` | `derivatives/transforms` | registrations |
| `freesurfer` | `derivatives/freesurfer_AOT` | FreeSurfer reconstructions |
| `pycortex` | `derivatives/pycortex` | pycortex surfaces |
| `videos`, `pictures` | `derivatives/stimuli/rescaled_final`, `derivatives/stimuli/pictures` | the stimuli |
| `video_annotations` | `derivatives/stimuli/annotations` | features and ratings of the videos |

## One Config for everything

Pass one `Config` to the classes you use. They then share their settings and
read the same copy:

```python
from AOTaccess.localizer_access import LocalizerAccess
from AOTaccess.subject import AOTSubject

cfg = Config()
sub = AOTSubject(1, config=cfg)
localizers = LocalizerAccess(config=cfg)
```

Adding a store to the package is described in {doc}`../reference/maintenance`.

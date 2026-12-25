# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

`AOTaccess` is a read-only Python API for the AOT ("Arrow of Time") 7T fMRI dataset: 8
subjects, 12 main sessions of 10 runs of 84 events (72 videos, 12 blanks), plus localizer and
anatomy sessions. Modules find files on a shared filesystem, build BIDS-style names and load
them. There is no processing code, and nothing here may write into the dataset.

## Setup, lint, test

```bash
pip install -e ".[dev]"
black AOTaccess/ tests/
flake8 AOTaccess/ tests/
pytest                             # everything; about 7 minutes with the dataset
pytest -m "not cluster"            # only tests that need no real data
pytest tests/test_config.py        # one file
```

Tests marked `@pytest.mark.cluster` read the real dataset and are skipped where it is not
mounted. In a git worktree run scripts with the worktree on `PYTHONPATH`, or an installed copy
of the package is imported instead. Library code supports Python 3.9.

## Architecture

- **`subject.py`: `AOTSubject`** is what users see. Its beta readers take
  `space="T1w" | "fsnative" | "fsLR"` and return `(trials, locations)`; `trial_table()`,
  `trial_data()`, gaze and ROI methods, and the writers `to_nifti` / `to_gifti` / `to_cifti`
  belong to it. `group.py: AOTGroup` calls the same methods for several subjects.
- **One class per kind of data** in `*_access.py`, each taking `(root_dir=None, config=None)`.
  For the betas: `glmsingle_access` (volumes), `surface_beta_access` (fsnative), `cifti_access`
  (fsLR). `grayordinates.py` holds the locations of a CIFTI file.
- **`trial_data.py`** joins gaze, memory task and online ratings to the trial table.
- **`discovery.py`**: what exists. **`naming.py`**: identifiers. **`errors.py`**: exceptions.
- **`coverage.py`**: what the dataset should hold, next to what is there.
- **`release/`**: `rules.yml` says what may be published; `aot-release audit` applies it.
- **`aot_access.py`: `AOTAccess`** is the older facade over some of the classes. Add new
  features to `AOTSubject`.

## Facts that are easy to get wrong

- **Rows.** Betas have 720 rows per session, blanks have none. `beta_index` in the trial table
  is the row, in every space. `trial` counts events of a run from 0 and is what the gaze
  readers take; `trial_nr` is the number in `events.tsv` and in the gaze samples (2 to 85) and
  needs `by="trial_nr"`.
- **Repetitions.** All four viewings of a video are in one session: twice `fw`, twice `rv`.
- **Units.** `get_betas` gives percent signal change; `get_run_betas` and `get_video_betas` are
  z-scored by default, over both directions together. So the mean of all `fw` trials is minus
  the mean of all `rv` trials.
- **Working set.** T1w data are flat over a per-subject brain mask, by default FreeSurfer's
  dilated cortex (`cortex_dil`), without subcortex. No mask is applied to `fsnative` and `fsLR`.
- **NaN is missing, zero is data** in the betas. `to_nifti` writes 0 outside the selection, the
  other writers NaN.
- **HCP space** comes from the CIFTI files only. Some cortical locations are NaN: average with
  `np.nanmean`.
- **ROIs** are the subject's own labels in every space (`roi=`). In `fsLR` they come from the
  subject's 170k label file; the group's file is used only where the library has no other. An
  ROI without a voxel raises `EmptyROIError`; it is never an empty selection. Names repeat
  between atlases, so keep the atlas with the name. Cortical ROIs in MNI space are approximate.
- **Voxel sizes** are `2p0mm` (default) and `1p25mm`. The raw data are about 1.7 mm; there are no
  derivatives at that size.
- **Runs.** Some raw runs were aborted. `discovery.runs` gives the analysed ones.

## Manifests

`ROIAccess` and `LocalizerAccess` hard-code no names or paths. They read `MANIFEST.yaml` of the
ROI library and one `manifest.yaml` per localizer (`floc`, `time`, `prf`), including the path
templates. The name of the MNI template comes from there too, and so do the ROIs that a subject
lacks: use `ROIAccess.missing_rois`, because the raw key also lists ROIs that are empty in some
files only. A localizer folder counts only if its manifest names that folder. ROI volumes in the
folder `fsnative_volume` are on the grid of the T1w betas.
`schemas/localizer-manifest.example.yaml` documents the localizer schema.

## Paths

`Config` resolves a store name either through `settings.yml` (override with `AOT_SETTINGS` or
`settings_path`) or, with `root_dir=`, through `_RELATIVE_LAYOUT` in `config.py`.

**A new store needs four entries**, and tests fail while one is missing: `settings.yml`,
`_RELATIVE_LAYOUT`, a store with rules in `release/rules.yml`, and expected files plus
`KNOWN_ENTRIES` in `coverage.py`. New files in an existing store need the last two. See
`docs/reference/maintenance.md`.

Expected files in `coverage.py` are written from the design of the study, never derived from
the disk.

## Conventions

- Format identifiers with `fmt_sub` / `fmt_ses` / `fmt_run` / `fmt_video`, never inline. They
  accept ints, numpy ints, whole floats and labels; sessions may be names (`pRF`, `fLocDur`).
- GLMsingle file names are built by the helpers in `glmsingle_access.py` (`MODEL_ENTITY_MAP`,
  `build_per_session_bids_nii`, ...).
- Missing files raise `DataNotFoundError` with the full path; it is also a `FileNotFoundError`.
  Readers never return `None`. Impossible arguments raise `ValueError` that lists the options.
- `direction` is `"fw"` or `"rv"`.
- `torch` is optional and imported inside the functions that use it.
- Methods named `_temp_*` have fixed paths to unfinished data. Do not build on them.
- Keep personal information and secrets out of code, tests, docs and logs.
- When you change behaviour, update the page in `docs/user_guide/`, the changelog, and
  `docs/api/index.rst` for a new module.

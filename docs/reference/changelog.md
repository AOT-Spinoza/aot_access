# Changelog

There has been no numbered release yet. The newest changes come first.

## December 2026

### New

- **Betas in three spaces.**
  {meth}`~AOTaccess.subject.AOTSubject.get_betas`,
  {meth}`~AOTaccess.subject.AOTSubject.get_run_betas` and
  {meth}`~AOTaccess.subject.AOTSubject.get_video_betas` take
  `space="T1w"`, `"fsnative"` or `"fsLR"`, with `hemi`, `structure`, `atlas` and
  `zscore`. See {doc}`../user_guide/betas`.
- {meth}`~AOTaccess.subject.AOTSubject.to_cifti` and
  {meth}`~AOTaccess.subject.AOTSubject.to_gifti` write results next to
  {meth}`~AOTaccess.subject.AOTSubject.to_nifti`.
- New classes {class}`~AOTaccess.cifti_access.CiftiAccess` for the CIFTI betas
  and {class}`~AOTaccess.grayordinates.Grayordinates` for their locations.
- `trial_table()` has the columns `trial_nr` and `beta_index`.
- {meth}`~AOTaccess.subject.AOTSubject.trial_data`: gaze, memory task and online
  ratings per trial. See {doc}`../user_guide/behavior_and_gaze`.
- **Online behaviour with confidence.** The annotation `behavior_sdt_confidence`
  gives sensitivity `dprime_conf` and criterion `c_conf` from choice and confidence
  together. Read it with
  {meth}`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_video_behavior_sdt_confidence`,
  `read_behavior_sdt_confidence_table` and `read_behavior_sdt_confidence_meta`.
  `trial_data()` has the new columns `online_dprime_conf` and
  `online_criterion_conf`. The standard `behavior_sdt` is unchanged. See
  {doc}`../user_guide/behavior_and_gaze`.
- {class}`~AOTaccess.eyetracking_access.EyetrackingAccess` reads the 1000 Hz gaze
  of 959 main-task runs per trial, per video and per video frame, in degrees from
  the fixation mark, pixels or positions within the clip. `read_qc()` says which
  runs passed the quality control. See {doc}`../user_guide/behavior_and_gaze`.
- **Heart rate and breathing.** {class}`~AOTaccess.physio_access.PhysioAccess` reads
  the finger pulse and the breathing belt of 1071 runs, every heartbeat and breath,
  and measures per trial. It gives the phase in the heart cycle and in the breath at
  any time, heart rate variability, and nuisance regressors for the BOLD images. See
  {doc}`../user_guide/physio`.
- Readers for the memory task in the scanner:
  {meth}`~AOTaccess.memoryscore_access.MemoryScoreAccess.read_memory_trials` and
  others.
- {class}`~AOTaccess.localizer_access.LocalizerAccess` reads the category and
  duration localizers: `conditions`, `read_trials`, `read_betas`,
  `read_timeseries`, `reliability_null` and `cifti_path`.
- **ROIs in `fsLR`.** `roi=` and `atlas=` work with `space="fsLR"`, for every atlas
  except `fs_aseg`, and select the subject's own labels as in the other spaces.
  {meth}`~AOTaccess.roi_access.ROIAccess.read_cifti_dlabel` and `cifti_dlabel_path`
  take `sub` for these files. See {doc}`../user_guide/rois_and_groupings`.
- {meth}`~AOTaccess.roi_access.ROIAccess.atlas_rois` takes `subject`, and
  {meth}`~AOTaccess.roi_access.ROIAccess.missing_rois` takes `atlas`.
- 7T quantitative anatomy:
  {meth}`~AOTaccess.anatomy_access.AnatomyAccess.read_anat7t` reads the maps at
  0.5 mm, or with `resolution="2p0mm"` or `"1p25mm"` on the grid of the betas.
  {meth}`~AOTaccess.anatomy_access.AnatomyAccess.read_anat7t_surface` reads them at
  10 cortical depths on the vertices of the fsnative betas. `anat7t_depths` lists
  the depths and `anat7t_maps` the maps. The resampled files are being added to
  the dataset; until then these calls raise a `DataNotFoundError`. See
  {doc}`../user_guide/anatomy_7t`.
- `python -m AOTaccess.coverage` and `aot-release audit` check the dataset. See
  {doc}`maintenance`.
- `read_sbref` has `dir="AP"` or `"PA"` for sessions with one image per
  direction.
- Store names `dataset`, `anatomy` and `anatomy_7t` in the configuration.

### Changed, may affect your results

- `read_trial_gaze`, `get_trial_gaze` and `read_eye_tracking_trial` take the column
  `trial` of `trial_table()`, which counts from 0. They took `trial_nr`, the number
  in `events.tsv`, which counts from 2. **An old call returns the gaze of two trials
  later without an error**, except for the last two trials of a run, which raise
  one. Pass `trial`, or add `by="trial_nr"`.
- `PrfAccess.read_srf_amplitude` and `read_srf_size` use the `norm` model by
  default, like the other named readers. They used `dog`.
- `get_video_gaze_array` always returns `(2, frames, 2)`. Row *i* is viewing *i*,
  and a viewing without eye tracking is NaN. Before, such a viewing was absent.
- `get_video_gaze_array` uses valid samples only, and a frame without one is NaN.
  Before, blinks and gaze outside the display counted as positions. Of the 4.0
  million frames with gaze, 0.4 % become NaN and 0.7 % change, 0.3 % by more than
  half a degree.
- The gaze filters of `apply_filters=True` work in degrees whatever `units` you
  ask for. With `"px"` and `"video"` they were applied to the wrong unit.
- **New version of the ROI library** (0.2.0). The masks and labels in the subject's
  own space were made again and are the same as before. The MNI volumes are new:
  they are now in MNI152NLin6Asym at 1.6 mm (`res-1p6mm`), and were in
  MNI152NLin2009cAsym at 1.25 mm. Cortical ROIs in MNI space are approximate. The
  label files named `170k` now fit the CIFTI betas; they held 32k surfaces.
- An ROI without a voxel or vertex in the file asked for raises
  {class}`~AOTaccess.errors.EmptyROIError`. In a list of ROIs it is left out with a
  warning. `"all"`, `rois(subject)` and `get_available_rois` leave out ROIs that the
  subject does not have, such as FreeSurfer's unused names.
- An ROI outside the brain mask and a mask that selects no voxel raise a `ValueError`
  instead of returning an empty array, and so does a mask that contains NaN.
  `get_roi_mask` warns when less than half of an ROI is inside the brain mask.
- `runs()` lists the runs that were analysed, without runs that were aborted.
- `get_session_uniqe_video_indexes` returns the videos in ascending order.
- `localizers()` lists a folder only if its manifest names that same folder, so
  backups no longer appear.
- Run part `"cv"` of the pRF fits is accepted for `r2` only, the one map it has.

### Changed, may break code

- The experiment design is read from the `events.tsv` files in BIDS. The
  arguments `quiet`, `run_number` and `root_expdesign_dir` and the store
  `AOTdesignsettings` are gone.
- Six annotation readers now read the files as they are. Segmentation and depth
  return arrays over frames; actions, keypoints, instances and objects return one
  dictionary per frame.
- `SurfaceBetaAccess` takes the dataset root as `root_dir` and checks file sizes
  and checksums only with `verify=True`.
- If your settings name an anatomy folder, only that one is used. The shared
  cluster folders are tried only when the settings name none.
- `LocalizerAccess.read_map` and `map_path` raise a `ValueError` for a keyword that
  the localizer does not have. Before, a mistake such as `res=` instead of
  `resolution=` was ignored and gave the default map.
- `trial_info` raises {class}`~AOTaccess.errors.DataNotFoundError` for a session or
  run that does not exist. It returned an empty table.
- `read_trial_gaze` raises a `ValueError` for unknown names in `columns`. It left
  them out.
- `get_roi_mask` has no arguments `space` and `res` any more. It never worked for
  another grid than that of the subject's betas; use `ROIAccess.read_mask` for that.
- `get_video_gaze_array` has no argument `sampling` any more. It had no effect.
- An unknown atlas raises a `ValueError` that lists the atlases. The name of the
  MNI template must be the one in the ROI manifest; `"MNI"` always works.
- `trial_table()` returns a copy.

### Fixed

- `AOTAccess.read_betas_from_video` works again.
- Numbers from a table, such as `973.0` or a numpy integer, are accepted for
  subjects, sessions, runs and videos. So are strings of digits: `"1"` means the
  same as `1`.
- `subjects()` and `sessions()` also find a copy of the dataset that holds only
  CIFTI or only surface betas.

## Before December 2026

- sub-006 is in the ROI library, like the other subjects.
- Volumetric ``res`` and ``cons`` now default to what the store actually
  offers instead of one global guess. Spaces and atlases are not built
  uniformly — MNI volumes exist only at ``1p25mm``, and ``fs_aseg``
  ships only ``cons="labels"`` — so the previous ``res="2p0mm"`` /
  ``cons="balanced"`` defaults resolved to nonexistent paths for
  ``space="MNI"`` and ``atlas="fs_aseg"`` for every subject. Both now
  resolve; explicit arguments behave as before.
- {meth}`~AOTaccess.roi_access.ROIAccess.refresh` drops the cached manifest, so
  that a long-running process can pick up a new version of the ROI library.
- New store-backed availability queries:
  {meth}`~AOTaccess.roi_access.ROIAccess.available_atlases`,
  {meth}`~AOTaccess.roi_access.ROIAccess.available_resolutions` and
  {meth}`~AOTaccess.roi_access.ROIAccess.available_cons`, plus
  {meth}`~AOTaccess.roi_access.ROIAccess.cons_info` for a level's
  description/threshold/sampling and
  {meth}`~AOTaccess.roi_access.ROIAccess.atlas_rois` for the per-atlas
  ROI list (``rois()`` pools names across atlases).
- Manifest provenance and build reporting surfaced from schema 1.1.0:
  {meth}`~AOTaccess.roi_access.ROIAccess.provenance`,
  {meth}`~AOTaccess.roi_access.ROIAccess.schema_version`,
  {meth}`~AOTaccess.roi_access.ROIAccess.build_status`,
  {meth}`~AOTaccess.roi_access.ROIAccess.build_warnings`,
  {meth}`~AOTaccess.roi_access.ROIAccess.failed_outputs` and
  {meth}`~AOTaccess.roi_access.ROIAccess.is_complete`. The store is
  rebuilt in place, so these are how you tell whether the tree you are
  reading is settled. All degrade cleanly on pre-1.1.0 manifests.
- Fixed {meth}`~AOTaccess.subject.AOTSubject.get_roi_mask` with
  ``query="all"``: it expanded to every ROI name in the manifest, pooled
  across atlases, then read them all under a single ``atlas=``, failing
  on the first foreign name. It now expands to the requested atlas's
  ROIs only.
- Fixed {meth}`~AOTaccess.group.AOTGroup.shared_sessions` raising
  ``TypeError`` for any cohort sharing a labelled session: session ids
  mix ints and strings, and ``"fLocDur"`` cannot be sorted against
  ``1``. Ints now sort first, then labels, matching
  {func}`~AOTaccess.discovery.sessions`.
- New annotation ``behavior_sdt``: sensitivity ``dprime`` and criterion ``c``
  (negative = bias towards "forward") of the online direction judgements, per
  video.
  {meth}`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_video_behavior_sdt`
  reads the file of one video. The table over all videos,
  {meth}`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_behavior_sdt_table`,
  is not in the dataset yet; until then its reader raises
  {class}`~AOTaccess.errors.DataNotFoundError`.
- sub-006, main-task sessions 11 and 12, and ``ses-fLocDur`` were added to the
  dataset, and the pRF store has a new folder layout with maps at both voxel
  sizes.
- New condition-level localizer betas in the GLMsingle per_video store
  (``Dur`` and ``fLoc`` subdirectories next to ``fw``/``rv``) are
  readable via
  {meth}`~AOTaccess.glmsingle_access.GLMSingleAccess.read_condition_betas`,
  with {meth}`~AOTaccess.glmsingle_access.GLMSingleAccess.list_conditions`
  enumerating the verbatim desc prefixes.
- R² masking in {class}`~AOTaccess.prf_access.PrfAccess` is now NaN-fill
  in both {meth}`~AOTaccess.prf_access.PrfAccess.read_param` and
  {meth}`~AOTaccess.prf_access.PrfAccess.read_noiseceiling` (upstream had
  changed only ``read_param``, leaving docstring, tests and the
  noise-ceiling path on the old zero-fill contract). NaN keeps masked
  voxels out of downstream statistics where 0 is a valid parameter value.
- Named pRF readers ``read_srf_amplitude`` / ``read_srf_size`` for the
  surround-ratio maps of the ``dog`` and ``norm`` models.
- {class}`~AOTaccess.roi_access.ROIAccess` raises
  {class}`~AOTaccess.errors.DataNotFoundError` (instead of ``KeyError``)
  for subjects missing from the ROI library manifest.
- Removed ``AnatomyAccess._temp_read_crop_resampled_T1``: the 1.7 mm
  fiducial grid no longer exists on disk for any subject (anat-3T holds
  ``res-2p0mm`` and ``res-1p25mm`` for all eight subjects); use
  {meth}`~AOTaccess.anatomy_access.AnatomyAccess.read_t1w`.
- {func}`~AOTaccess.brain.compute_brain_mask` is now the canonical
  brain-mask dispatcher — it picks the recipe by ``kind=``
  (``"cortex_dil"`` default, plus ``"cortex"`` / ``"cortex_sm"`` /
  ``"ncsnr"`` / ``"r2"``). The legacy single-session R² > 0 primitive
  was renamed {func}`~AOTaccess.brain.compute_r2_brain_mask` so its
  name matches what it does; the dispatcher and the renamed primitive
  read consistently when you scan ``brain.py``. Existing callers of the
  old single-session ``compute_brain_mask(sub, ses=1, ...)`` call
  signature need to swap to ``compute_r2_brain_mask`` (one rename, no
  signature change). {class}`~AOTaccess.subject.AOTSubject` delegates
  through the same name-set internally; nothing changes at the
  subject level.
- Default brain mask flipped to the dilated FreeSurfer cortex GM
  (``"cortex_dil"``, ~98 k voxels at 2 mm).
  {class}`~AOTaccess.subject.AOTSubject` now takes a ``default_mask``
  constructor argument selecting the working set:
  ``"cortex_dil"`` (default) / ``"cortex"`` / ``"cortex_sm"`` for
  anatomical masks; ``"ncsnr"`` (or ``"r2"`` as an alias) for the new
  data-driven mask. The anatomical default keeps low-R² cortex (DMN)
  in the working set without needing a custom ``mask=`` argument.
  Existing ``mask=``/``roi=`` selectors are unchanged.
- New session-averaged signal mask:
  {func}`~AOTaccess.brain.compute_ncsnr_brain_mask` reads
  ``noiseceiling_dir-{fw,rv}`` for every main-task session, averages
  across (session × direction), and thresholds. Exposed on
  {class}`~AOTaccess.subject.AOTSubject` as
  {meth}`~AOTaccess.subject.AOTSubject.get_glmsingle_ncsnr_mask`
  (cached per ``threshold``). The legacy single-session R² > 0 mask is
  still reachable as
  {meth}`~AOTaccess.subject.AOTSubject.get_glmsingle_r2_mask` (and the
  underlying {func}`~AOTaccess.brain.compute_r2_brain_mask`) for
  diagnostics.
- Motion-energy features migrated to per-(video, direction, rate) HDF5.
  {meth}`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_motion_energy_features`
  now prefers ``.../motion_energy/<bank>/NNNN_{fw,rv}.h5``
  (dataset ``/motion_energy``, shape ``(n_frames, n_filters)``, already
  log-compressed by pymoten) and transparently falls back to the legacy
  ``.npy`` with a one-time ``DeprecationWarning`` while the conversion
  is in progress. New
  {meth}`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_motion_energy_summary`
  reads ``/motion_energy_summary`` (shape ``(n_filters,)``) — the per-video
  temporal mean of the per-frame array (Nishimoto / Gallant-lab canonical
  pooling: compress once, average over time). Raises
  {class}`~AOTaccess.errors.DataNotFoundError` until the summary dataset
  is written.
- FreeSurfer cortex gray-matter masks via
  {meth}`~AOTaccess.anatomy_access.AnatomyAccess.read_gray_matter_mask` and
  {meth}`~AOTaccess.subject.AOTSubject.get_gray_matter_mask`. Three
  variants (`"cortex"`, `"cortex_dil"`, `"cortex_sm"`); return type follows
  the variant (bool for binary, float for soft). Shares the affine with
  `space-T1w_res-XpXmm` derivatives, so it slots into `mask=` on every
  voxel-valued method without resampling.
- BIDS-compliant filename conventions adopted across the dataset:
  `space-T1w` / `space-MNI` for volumes (paired with `res-1p25mm` /
  `res-2p0mm`), `space-fsnative` / `space-fsaverage` reserved for
  surfaces. The API enforces surface vs volume labels with clear errors
  on misuse.
- Manifest-driven access for ROIs ({class}`~AOTaccess.roi_access.ROIAccess`)
  and localizers ({class}`~AOTaccess.localizer_access.LocalizerAccess`).
- {class}`~AOTaccess.subject.AOTSubject` — primary per-subject access
  object; flat-voxel ``(n_trials, n_voxels)`` API anchored by a per-subject
  brain mask; round-trip {meth}`~AOTaccess.subject.AOTSubject.to_nifti`.
- {meth}`~AOTaccess.subject.AOTSubject.get_run_betas` composes a run from
  per-video files in trial order, picking the right repetition (0 or 1)
  per trial.
- Discovery module ({mod}`AOTaccess.discovery`).
- Unified {class}`~AOTaccess.config.Config` layer; `AOT_SETTINGS` env var
  + `root_dir` mode for relocated datasets.
- Consistent error hierarchy
  ({class}`~AOTaccess.errors.AOTAccessError` family).
- `pytest` test suite (cluster-marked tests for real-data, pure-unit tests
  for path / manifest logic).
- Documentation site (this one).

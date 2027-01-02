# Changelog

```{admonition} Authoring TODO
:class: note
Maintained per release. Currently pre-release; see the git log on the
`api-improvements` branch for granular history.
```

## Unreleased

- **Depth maps from Depth Anything V2.** The MiDaS depth maps in
  `derivatives/stimuli/annotations` are replaced by maps from Depth Anything V2
  (Large; licence CC-BY-NC-4.0, so not for commercial use), and
  {meth}`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_depth_estimation`
  reads those: one map per frame, `(frame, row, column)`, larger is nearer, no
  unit, and a scale that can shift from frame to frame. The method could not read
  the old files: it looked for another file name and another dataset name than
  they had.
- **Heart rate and breathing.** {class}`~AOTaccess.physio_access.PhysioAccess`
  reads `derivatives/physio`: finger pulse and breathing belt on the clock of the
  images (`t_scan`), every heartbeat and breath with a quality mark, and a trial
  table with the keys of the eye-tracking one. It gives the cardiac and breathing
  phase and the heart rate at any time, heart rate variability in any window, and
  nuisance regressors for the BOLD images (RETROICOR, heart rate and breathing
  volume with their response functions) for the 0.9 s and the 1.6 s series. Values
  that cannot be trusted are NaN. One of the two recording units writes heartbeats
  0.25 s late; phases take this out unless `aligned=False`. Entry points:
  {meth}`~AOTaccess.subject.AOTSubject.get_cardiac_phase`,
  {meth}`~AOTaccess.subject.AOTSubject.get_trial_physio`,
  {meth}`~AOTaccess.subject.AOTSubject.get_nuisance_regressors`, and on the facade
  {meth}`~AOTaccess.aot_access.AOTAccess.read_physio_trial` /
  `read_nuisance_regressors`. Guide: {doc}`../user_guide/physio`. Example:
  `docs/examples/plot_12_heart_and_breathing.py`.
- **Eye-tracking access.** {class}`~AOTaccess.eyetracking_access.EyetrackingAccess`
  reads `derivatives/eyetracking` (v1.1): 1000 Hz EyeLink samples for 959 AOT
  runs, a per-run trial table whose `trial` is the 0-based movie-event index of
  {meth}`~AOTaccess.subject.AOTSubject.trial_table`, the three time bases
  (`t_el`, `t_exp`, `t_scan`), visual angle about the fixation mark
  (0.010599 deg/px, clip ±5.698 × ±4.007°), video-relative `u_video`/`v_video`,
  pupil traces and valid/blink/saccade masks. Entry points:
  {meth}`~AOTaccess.subject.AOTSubject.get_trial_gaze` (also `by="trial_nr"` for
  the raw `events.tsv` trial number), `get_video_gaze`, `get_video_gaze_array`,
  and the facade methods
  {meth}`~AOTaccess.aot_access.AOTAccess.read_eye_tracking_trial` /
  `read_eye_tracking_video`. Per-run QC (`qc_runs.tsv`: filtered valid fraction,
  inclusion, clock alignment) is exposed via `EyetrackingAccess.read_qc()`.
  Example: `docs/examples/plot_11_gaze_per_trial.py`.
- sub-006 is now a first-class ROI subject. The `aot_rois` toolchain
  added it to the library on 2026-08-21 (556 ROIs, matching sub-005;
  `missing_rois` empty) and bumped the manifest to schema 1.1.0. Its
  masks land on the (65, 75, 86) grid its GLMsingle betas use, so
  {meth}`~AOTaccess.subject.AOTSubject.get_roi_mask` indexes them
  directly with no resampling.
- Volumetric ``res`` and ``cons`` now default to what the store actually
  offers instead of one global guess. Spaces and atlases are not built
  uniformly — MNI volumes exist only at ``1p25mm``, and ``fs_aseg``
  ships only ``cons="labels"`` — so the previous ``res="2p0mm"`` /
  ``cons="balanced"`` defaults resolved to nonexistent paths for
  ``space="MNI"`` and ``atlas="fs_aseg"`` for every subject. Both now
  resolve; explicit arguments behave as before.
- The ROI store is rebuilt in place, so the ``cons`` resolver never
  substitutes an *ordinary* level read from a partial directory listing:
  the toolchain writes levels in order, and a first-ever build passes
  through a window where an atlas shows only ``strict``. A level that
  co-occurs with ``balanced`` elsewhere in the subject's store is
  interchangeable and standing alone means mid-write (fall back, get a
  path-not-found); one that never co-occurs with it — ``fs_aseg``'s
  ``labels`` — really is its atlas's only level and is substituted.
  {meth}`~AOTaccess.roi_access.ROIAccess.refresh` drops the cached
  manifest and listings so a long-running process can pick up a build
  that landed under it.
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
  {func}`~AOTaccess.discovery.sessions`. Latent until sub-006 and its
  contemporaries gained ``ses-fLocDur``.
- Adapted to the July/August 2026 dataset arrivals: sub-006 joined the
  cohort across bids / aot_prep / glmsingle (13 sessions), subjects
  003–008 gained ``ses-fLocDur`` localizer sessions plus completion
  sessions 11/12, and the pRF localizer store migrated to a
  ``sub-*/space-{space}/res-{resolution}`` layout with a new
  ``res-1p25mm`` grid rolling out. The hardcoded discovery test now
  expects subjects 1–8, and pRF cluster tests target subjects with
  data (skipping the fit-map reads while the fitting pipeline
  repopulates ``fits/`` — currently every fit lives in a
  ``fits_old*`` rename that no manifest template reaches).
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
- Named pRF readers ``read_srf_amplitude`` / ``read_srf_size`` cover the
  DoG (and on-disk norm) surround-ratio maps;
  {meth}`~AOTaccess.prf_access.PrfAccess.get_method_list` now reports
  them. The manifest example drops phantom ``sub-002`` and declares
  ``srf_amplitude``/``srf_size`` for ``norm`` too, matching disk.
- {class}`~AOTaccess.roi_access.ROIAccess` raises
  {class}`~AOTaccess.errors.DataNotFoundError` (instead of ``KeyError``)
  for subjects missing from the ROI library manifest — e.g. sub-006
  until the library is regenerated. Volume-mask docstrings now use the
  canonical ``T1w``/``MNI`` space labels.
- Removed ``AnatomyAccess._temp_read_crop_resampled_T1``: the 1.7 mm
  fiducial grid no longer exists on disk for any subject (anat-3T holds
  ``res-2p0mm`` and ``res-1p25mm`` for all eight subjects); use
  {meth}`~AOTaccess.anatomy_access.AnatomyAccess.read_t1w`.
- ``Config`` relative layout entries may list candidate paths;
  ``AOTdesignsettings`` now resolves on both the VU share and Snellius
  (folding in the ``snellius`` branch fix).
- {func}`~AOTaccess.brain.compute_brain_mask` is now the canonical
  brain-mask dispatcher — it picks the recipe by ``kind=``
  (``"cortex_dil"`` default, plus ``"cortex"`` / ``"cortex_sm"`` /
  ``"ncsnr"`` / ``"r2"``). The legacy single-session R² > 0 primitive
  was renamed {func}`~AOTaccess.brain.compute_r2_brain_mask` so its
  name matches what it does; the dispatcher and the renamed primitive
  read consistently when you scan ``brain.py``. Existing callers of the
  old single-session ``compute_brain_mask(sub, ses=1, ...)`` call
  signature need to swap to ``compute_r2_brain_mask`` (one rename, no
  signature change). :class:`~AOTaccess.subject.AOTSubject` delegates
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
  :meth:`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_motion_energy_features`
  now prefers ``.../motion_energy/{16,32}hz/NNNN_{fw,rv}.h5``
  (dataset ``/motion_energy``, shape ``(n_frames, n_filters)``, already
  log-compressed by pymoten) and transparently falls back to the legacy
  ``.npy`` with a one-time :class:`DeprecationWarning` while the conversion
  is in progress. New
  :meth:`~AOTaccess.stimulus_info_access.StimuliInfoAccess.read_motion_energy_summary`
  reads ``/motion_energy_summary`` (shape ``(n_filters,)``) — the per-video
  temporal mean of the per-frame array (Nishimoto / Gallant-lab canonical
  pooling: compress once, average over time). Raises
  :class:`~AOTaccess.errors.DataNotFoundError` until the summary dataset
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

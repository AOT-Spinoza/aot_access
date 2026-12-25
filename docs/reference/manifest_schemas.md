# Manifest schemas

Two kinds of manifest tell the API what exists and where the files are. The
pipelines that make the data write them; the API only reads them.

## ROI library: `derivatives/roi/MANIFEST.yaml`

Read by {class}`~AOTaccess.roi_access.ROIAccess`. The main keys, shortened from
the installed file:

```yaml
manifest_schema_version: 2.0.0
generated_at: ...
subjects:
  sub-006:
    rois: [V1v, V1d, ...]
    missing_rois:                # why files are empty or absent, as text
      IPS5: "wang_2015: empty in fsnative volume res-2p0mm (R; ...); ..."
    empty_outputs:               # the same, one entry per kind of file
      - {atlas: wang_2015, roi: IPS5, hemi: R, template: fsnative_volume_mask_per_hemi,
         res: 2p0mm, cons: [strict, balanced, ...]}
    absent_outputs: [...]        # files that do not exist, in the same form
    absent_atlases: []
atlases:
  wang_2015:
    full_name: Wang Retinotopic Atlas (2015 release, fsaverage)
    citation: ...
    license: ...
    rois: [V1v, V1d, ...]
    rois_by_hemi: {L: [...], R: [...], bilateral: [...], ...}
    conservativeness_levels: [strict, balanced, ...]
conservativeness_levels:         # strict, balanced, liberal, thick, ...
  balanced: {...}
resolutions:
  fsnative: [1p25mm, 2p0mm]      # the T1w volumes
  mni: [1p6mm]
spaces: [fsnative, fsaverage, MNI152NLin6Asym, fsLR32k, fsLR170k]
path_templates:
  fsnative_volume_mask_bilateral:
    template: "<path with {placeholders}>"
    parameters: [...]            # the placeholders
    atlases: [...]               # the atlases that have such files
build_status: {completed: true, ...}
file_index_table: {path: index.tsv, ...}   # one row per data file, with its size
```

Everything the API knows about names, spaces and paths comes from here. A new
atlas needs no code. A new MNI template needs none either, because the name is
read from `spaces`. Manifests of version 1, without `empty_outputs` and without
`atlases` in the path templates, can still be read.

An atlas may later declare `groupings`, named lists of its ROIs. They belong to
that atlas alone: a group `face` in two atlases is two different groups. No atlas
declares any yet.

## Localizers: `derivatives/localizers/<name>/manifest.yaml`

One per localizer, read by
{class}`~AOTaccess.localizer_access.LocalizerAccess`. A commented example is in
the repository: `schemas/localizer-manifest.example.yaml`.

```yaml
manifest_schema_version: 1.0.0
localizer: prf                   # must be the name of the folder
kind: parametric                 # parametric: model fits; contrast: GLM contrasts
session: ses-pRF
subjects: [sub-001, ...]
defaults:                        # used for whatever the caller leaves out
  model: gauss
  space: T1w
  resolution: 2p0mm
  runpart: all
  rec: nordicstc
models:                          # parametric localizers only
  gauss: {full_name: 2D Gaussian pRF}
  dog: {full_name: Difference-of-Gaussians pRF}
  norm: {full_name: Divisive-normalization pRF}
maps:                            # the names that read_map accepts
  ecc: {full_name: eccentricity, models: [gauss, dog, norm], template: param_map}
  surr_size: {full_name: surround size, models: [dog, norm], template: param_map}
path_templates:
  param_map:
    template: "<path with {placeholders}>"
    parameters: [sub, map, model, space, resolution, runpart, rec]
```

Localizers with single trials (`floc`, `time`) also declare `task`, one map of
`kind: betaseries` per condition, and the path templates `trials`, `betaseries`
and `mask`. `read_trials` and `read_betas` rely on them.

A folder whose manifest names another localizer is ignored. That keeps backups
and working copies out of `localizers()`.

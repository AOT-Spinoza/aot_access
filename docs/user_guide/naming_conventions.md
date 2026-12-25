# Naming conventions

File names follow BIDS: pairs of `key-value` joined by underscores. The API
builds them for you; this page helps when you read the files yourself.

## Spaces

| In the API | In file names | What it is |
|---|---|---|
| `"T1w"` | `space-T1w` | the subject's own volume |
| `"fsnative"` | `fsnative` | the subject's own FreeSurfer surfaces |
| `"fsLR"` | `space-fsLR_den-170k` | HCP grayordinates |
| `"MNI"` | the full template name, such as `space-MNI152NLin6Asym` | group volume of the ROI library |
| | `space-fsaverage` | FreeSurfer's group surfaces, ROI library only |

Which MNI template the ROI library uses is written in its manifest, and `"MNI"`
always means that one. Its full name works too; another template name raises an
error.

In the ROI library the folder of the T1w volumes is called `fsnative_volume`.
These masks are on the same grid as the `T1w` betas.

## Resolution

Voxel sizes are written with a `p` for the decimal point: `res-2p0mm` and
`res-1p25mm`. In Python pass `"2p0mm"` or `"1p25mm"`. The data were acquired at
1.7 mm and resampled to these two grids during preprocessing. ROIs in MNI space
are at `res-1p6mm`.

## Examples

```text
sub-001_ses-01_space-T1w_res-2p0mm_model-TYPED_desc-betasmd.nii.gz
sub-001_ses-01_task-AOT_space-fsLR_den-170k_desc-betas_bold.dscalar.nii
sub-001_atlas-wang_2015_hemi-L_label-V1v_res-2p0mm_cons-balanced_mask.nii.gz
sub-001_space-MNI152NLin6Asym_atlas-wang_2015_label-V1v_res-1p6mm_cons-balanced_mask.nii.gz
sub-001_space-fsLR_den-170k_atlas-wang_2015_dlabel.nii
sub-001_ses-fLocDur_task-fLoc_space-T1w_res-2p0mm_contrast-facesVsOthers_stat-t_statmap.nii.gz
```

`cons-` says how generously a surface ROI was turned into voxels; see
{doc}`rois_and_groupings`.

## Subjects, sessions, runs

Pass numbers or labels, as you like: `1`, `"001"` and `"sub-001"` are the same
subject. Main-task sessions are `ses-01` to `ses-12`, the localizer sessions
`ses-pRF` and `ses-fLocDur`.

## Direction

`fw` is a video played forward, `rv` the same video reversed. The two letters
appear in stimulus names (`0001_fw.mp4`), in trial tables and in folder names.

## GLMsingle models

| In the API | In file names |
|---|---|
| `TYPEA_ONOFF` | `model-TYPEA` |
| `TYPEB_FITHRF` | `model-TYPEB` |
| `TYPEC_FITHRF_GLMDENOISE` | `model-TYPEC` |
| `TYPED_FITHRF_GLMDENOISE_RR` (default) | `model-TYPED` |

The `fsnative` and `fsLR` betas exist for the last model only.

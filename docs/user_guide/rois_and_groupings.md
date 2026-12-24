# ROIs and groupings

The ROI library holds published atlases, mapped to every subject. It describes
itself in `derivatives/roi/MANIFEST.yaml`, and the API takes names, spaces and
file locations from there. When atlases or templates are added to the library
they appear in the API without a code change.

## Reading an ROI

```python
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
sub.get_roi_mask("V1v").sum()                                      # 544 voxels
sub.get_roi_mask(["V1v", "V1d"])                                   # union
sub.get_roi_mask("all", atlas="glasser_2016")                      # the whole atlas
sub.get_roi_mask("mFus_faces", atlas="rosenke_2021", hemi="R", cons="strict")
```

The result is one 3-D boolean mask on the grid of the betas, limited to the
subject's brain mask. A warning appears when more than half of an ROI falls
outside the brain mask, as happens for subcortical ROIs with a cortical mask. For
masks on another grid use `ROIAccess.read_mask`, described below.
`roi=` and `atlas=` in `get_betas` and the other readers work the same way, also
for `space="fsnative"`.

| Argument | Default | Meaning |
|---|---|---|
| `atlas` | `"wang_2015"` | which atlas |
| `hemi` | both | `"L"` or `"R"` |
| `cons` | `"balanced"`, or `"labels"` for `fs_aseg` | how generously surface ROIs are turned into voxels: `strict`, `balanced`, `liberal`, `thick` and four others |

## The atlases

| Name | ROIs | Source |
|---|---|---|
| `wang_2015` | 25 | probabilistic maps of visual topography |
| `glasser_2016` | 360 | HCP multimodal parcellation |
| `rosenke_2021` | 18 | functional atlas of visual cortex |
| `fs_aparc_dk`, `fs_aparc_a2009s`, `fs_aparc_dkt` | 35, 75, 35 | the subject's own FreeSurfer parcellations |
| `fs_aseg` | 44 | the subject's own FreeSurfer volume segmentation, with subcortical regions |

Names differ between atlases, also in their spelling: V1 is `V1v` and `V1d` in
`wang_2015`, `v1v` and `v1d` in `rosenke_2021`, `L_V1_ROI` and `R_V1_ROI` in
`glasser_2016`. There are no hand-drawn ROIs in the library yet.

## The library itself

{class}`~AOTaccess.roi_access.ROIAccess` gives access to everything else: other
spaces, group maps, paths and the state of the library.

```python
from AOTaccess.roi_access import ROIAccess

roi = ROIAccess()
roi.atlases()
# ['wang_2015', 'glasser_2016', 'rosenke_2021', 'fs_aparc_dk',
#  'fs_aparc_a2009s', 'fs_aparc_dkt', 'fs_aseg']
roi.atlas_rois("wang_2015")[:3]              # ['V1v', 'V1d', 'V2v']
roi.atlas_info("wang_2015")["citation"]

roi.read_mask(1, "V1v").sum()                # 572, not limited to the brain mask
roi.read_mask(1, "V1v", space="MNI")         # the subject's ROI in MNI space
roi.read_surface_label(1, "V1v", hemi="L")   # one value per fsnative vertex
roi.read_group_probseg("V1v", hemi="L")      # share of subjects per MNI voxel
roi.mask_path(1, "V1v")                      # the file

roi.is_complete()                            # did the last build finish?
roi.build_warnings()                         # and what did it report?
```

`space="MNI"` stands for the MNI template of the installed library;
`roi.spaces()` names it. Resolutions are not the same in every space, so leave
`res` out, or ask `available_resolutions` and `available_cons`.

## CIFTI labels

The group atlases also exist as CIFTI label files for the 32k surfaces, which
{meth}`~AOTaccess.roi_access.ROIAccess.read_cifti_dlabel` reads.

```{note}
The files named `fsLR170k` in the current library hold 32k surfaces as well and
do not fit the 170k betas. Reading them raises a `ValueError` that says so.
```

## Groupings

Named groups of ROIs, such as all face areas of an atlas, are prepared in the
manifest schema but not present in the library yet. Until then pass a list of
names.

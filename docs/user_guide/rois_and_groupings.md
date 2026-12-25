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
outside the brain mask, as happens for subcortical ROIs with a cortical mask, and
a `ValueError` when all of it does. For masks on another grid use `ROIAccess.read_mask`, described below.
`roi=` and `atlas=` in `get_betas` and the other readers work the same way, in
all three spaces. They always select the subject's own labels.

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
`glasser_2016`. Two atlases can also use one name for regions that are not equal, so
always give the atlas. There are no hand-drawn ROIs in the library yet.

Every atlas has its own terms of use and asks for a citation; see
`atlas_info(name)` and the README of the library.

## Empty ROIs

Some ROIs have no voxels. FreeSurfer lists names that it does not use, such as
`corpuscallosum`, and a small ROI can fall between the voxels: `IPS5` of sub-006
has none at 2 mm in the right hemisphere with the default `cons`, but has some at
1.25 mm and on the surface. Asking for an empty ROI raises
{class}`~AOTaccess.errors.EmptyROIError`, with the reason from the manifest. In a
list of ROIs it is left out with a warning, and `"all"` takes only the ROIs that
the subject has.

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
len(roi.atlas_rois("fs_aparc_dkt"))          # 35
len(roi.atlas_rois("fs_aparc_dkt", subject=1))   # 31, without the empty ones
list(roi.missing_rois(1, "fs_aparc_dkt"))
# ['bankssts', 'corpuscallosum', 'frontalpole', 'temporalpole']
roi.atlas_info("wang_2015")["citation"]

roi.read_mask(1, "V1v").sum()                # 572, not limited to the brain mask
roi.read_mask(1, "V1v", space="MNI")         # the subject's ROI in MNI space
roi.read_surface_label(1, "V1v", hemi="L")   # one value per fsnative vertex
roi.read_group_probseg("V1v", hemi="L")      # share of subjects per MNI voxel
roi.mask_path(1, "V1v")                      # the file

roi.is_complete()                            # did the last build finish?
roi.build_warnings()                         # and what did it report?
```

`space="MNI"` stands for the MNI template of the installed library, now
`MNI152NLin6Asym` at 1.6 mm; `roi.spaces()` names it. Resolutions are not the same
in every space, so leave `res` out, or ask `available_resolutions` and
`available_cons`.

```{note}
In MNI space cortical ROIs are approximate, because the registration is tuned for
the subcortex. They are also larger than in the subject's own space. Compare
cortex between subjects in `fsLR`, or with the group maps on fsaverage.
```

## CIFTI labels

`get_betas(space="fsLR", roi=...)` finds an ROI in the CIFTI label files of the
library. You can also read these files yourself:

```python
roi.read_cifti_dlabel("wang_2015", sub=1).shape        # (1, 170494), the subject's own labels
roi.read_cifti_dlabel("wang_2015", den="170k").shape   # (1, 170494), one set for all subjects
roi.read_cifti_dlabel("wang_2015").shape               # (1, 64984), the same for 32k surfaces
```

The subject's own labels were moved from the `fsnative` surface to `fsLR`, so
they cover the same cortex as `roi=` in the other spaces, and the columns of an
ROI differ a little between subjects. The two kinds of labels agree at about 96 %
of the labelled locations in `wang_2015` and `rosenke_2021`, and at 98 % in
`glasser_2016`. The FreeSurfer atlases have CIFTI labels for single subjects only,
and `fs_aseg` has none: in `fsLR`, choose subcortical regions with `structure=`.

To compare the same columns in every subject, pass the group labels as a mask:

```python
labels = roi.read_cifti_mask(["V1v"], sub.grayordinates())    # without sub=: the group's
sub.get_betas(1, space="fsLR", mask=labels).shape             # (720, 714)
```

## Groupings

Named groups of ROIs, such as all face areas of an atlas, are prepared in the
manifest schema but not present in the library yet. Until then pass a list of
names.

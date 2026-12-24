# ROI library

```{admonition} Authoring TODO
:class: note
Lab-authored. Describe how the atlases were brought to each subject.
```

## Atlases

- **`wang_2015`**: probabilistic atlas of visual topography (Wang et al., 2015).
- **`glasser_2016`**: HCP multimodal parcellation (Glasser et al., 2016).
- **`rosenke_2021`**: functional atlas of occipitotemporal cortex (Rosenke et
  al., 2021).
- **`fs_aparc_dk`**, **`fs_aparc_dkt`**, **`fs_aparc_a2009s`**, **`fs_aseg`**:
  each subject's own FreeSurfer parcellations and volume segmentation.

Hand-drawn ROIs are not part of the library yet.

## From surface to volume

The surface atlases were turned into volume masks in eight ways, so that you can
choose how generous a mask is: `strict`, `balanced` (the default), `liberal`,
`thick`, and four samplers from pycortex (`pyc_nearest`, `pyc_trilinear`,
`pyc_line_nearest`, `pyc_line_trilinear`). The manifest describes each;
{meth}`~AOTaccess.roi_access.ROIAccess.cons_info` prints the description.
`fs_aseg` is a volume to begin with and has the single level `labels`.

## Group products

For every atlas there are maps in MNI space of the share of subjects in which a
voxel belongs to a region, and majority maps. For the three published atlases
there are also maps on fsaverage and CIFTI label files.

How to read all this is described in {doc}`../user_guide/rois_and_groupings`.

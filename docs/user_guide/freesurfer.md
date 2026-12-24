# FreeSurfer reconstructions

{class}`~AOTaccess.freesurfer_access.FreeSurferAccess` finds the files of each
subject's FreeSurfer reconstruction in `derivatives/freesurfer_AOT/`.

```python
from AOTaccess.freesurfer_access import FreeSurferAccess

fs = FreeSurferAccess()
fs.subjects()                    # ['fsaverage', 'sub-001', ..., 'sub-008']
fs.surf_path(4, "lh", "pial")    # .../sub-004/surf/lh.pial
fs.t1_mgz_path(4)                # .../sub-004/mri/T1.mgz
fs.ribbon_path(4)                # .../sub-004/mri/ribbon.mgz
fs.has_surfaces(4)               # True
fs.read_ribbon(4).shape          # (512, 512, 512)
```

The vertices of `surf/lh.*` and `surf/rh.*` are those of the `fsnative` betas
(see {doc}`betas`), in the same order:

```python
import nibabel as nib

from AOTaccess.surface_beta_access import SurfaceBetaAccess

points, faces = nib.freesurfer.read_geometry(fs.surf_path(1, "lh", "white"))
len(points), SurfaceBetaAccess().n_vertices(1, "L")    # (151042, 151042)
```

If a folder holds several reconstructions of one subject, for instance
`sub-004_edited` next to `sub-004`, name the other one with `variant="edited"`.
The dataset itself has one per subject.

## Anatomy on the functional grid

{class}`~AOTaccess.anatomy_access.AnatomyAccess` finds the anatomical images that
were resampled to the grid of the functional data:

```python
from AOTaccess.anatomy_access import AnatomyAccess

anatomy = AnatomyAccess()
anatomy.t2w_fiducial_path(4, resolution="1p25mm")
anatomy.fiducial_mask_path(4, resolution="1p25mm")
```

For the 7T images see {doc}`anatomy_7t`.

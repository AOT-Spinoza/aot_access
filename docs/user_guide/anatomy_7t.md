# 7T quantitative anatomy

Every subject has a 7T anatomy session at 0.5 mm: quantitative T1, T2\* and
susceptibility maps, vein and artery masks, and the contrast images they come
from. {class}`~AOTaccess.anatomy_access.AnatomyAccess` reads them by name, at
0.5 mm, on the grids of the betas, or on the cortical surface.

```python
import numpy as np
from AOTaccess.anatomy_access import AnatomyAccess

anat = AnatomyAccess()
anat.anat7t_maps()                    # every name with its unit and description
anat.available_anat7t(1)              # the names that exist for sub-001

img = anat.read_anat7t(1, "T1map")    # nibabel image, 0.5 mm, 512 x 512 x 512
t1 = np.asarray(img.dataobj, dtype=np.float32)      # ms
veins = np.asarray(anat.read_anat7t(1, "veins").dataobj) > 0
```

| Name | Unit | Content |
|---|---|---|
| `T1map` | ms | quantitative T1 (MP2RAGE) |
| `T2starmap` | ms | quantitative T2\* (multi-echo GRE), stored values stop at 300 |
| `Chimap` | ppm | magnetic susceptibility (QSM) |
| `veins`, `arteries` | binary | vessel masks; fractions from 0 to 1 where they are resampled |

The contrast images (`T1w`, `T2w`, `FLAIR`, `angio`, the four GRE echoes and
others) are in arbitrary units. `inplaneT2` does not exist for sub-001 and
sub-005.

## Next to the betas

```{note}
The resampled files of this section are being added to the dataset (December
2026). Until they are in place, these calls raise a `DataNotFoundError`. The
0.5 mm images are available.
```

Every image also exists on the 2.0 and 1.25 mm grids of the volume betas, and at
10 depths on the subject's own surfaces, so you do not have to resample anything
yourself. Ask for the same names:

```python
import numpy as np
from AOTaccess.subject import AOTSubject

sub = AOTSubject(2)                      # betas at 2.0 mm
anat = sub.anatomy                       # an AnatomyAccess

# volume: the brain mask selects the same voxels as in the betas
t1_voxels = anat.read_anat7t(2, "T1map", resolution="2p0mm").get_fdata()[sub.get_brain_mask()]
betas = sub.get_betas(1)                                  # (720, n); t1_voxels has n values

# surface: the vertices are those of the fsnative betas
t1_depths = anat.read_anat7t_surface(2, "T1map", hemi="L")            # (10, m)
surface_betas = sub.get_betas(1, space="fsnative", hemi="L")          # (720, m)

anat.anat7t_depths()                     # 0.05, 0.15, ... 0.95, from white (0) to pial (1)
np.nanmedian(t1_depths, axis=1)          # T1 from about 1730 ms near white matter to 2640 near the pia
```

Without `hemi` you get both hemispheres, left then right, like `get_betas`.

```{warning}
**Missing data is NaN in the resampled files, but 0 in the 0.5 mm images.** Use
`np.nanmean` and the like. `Chimap` and the vein maps have no data in 1 to 2 % of
the voxels of the default brain mask, and no map has data on the medial wall of
the surfaces. In the resampled vessel maps 0 means "no vessel".
```

- `veins` and `arteries` are no longer masks here but fractions from 0 to 1: how
  much of the voxel, or of the tissue around the point on the surface, is vessel.
  Choose your own threshold, for instance `veins < 0.05`.
- A 2 mm voxel mixes cortex, white matter and cerebrospinal fluid. To measure the
  cortex itself, use the surface or the 0.5 mm images.
- The cortex is about 5 voxels of 0.5 mm thick, so neighbouring depths are not
  independent. The first and last depths also contain some white matter and
  cerebrospinal fluid.
- The depths divide the cortex into layers of equal volume. The fsnative betas
  are an average over depth made with another rule: vertices correspond, depths
  only approximately.

The README in `derivatives/anat-7T/` describes how the files were made and what
else to keep in mind.

## At 0.5 mm, with FreeSurfer

The 0.5 mm images are on the grid of the subject's FreeSurfer reconstruction,
voxel for voxel, so the ribbon selects cortex directly:

```python
from AOTaccess.freesurfer_access import FreeSurferAccess

ribbon = np.asarray(FreeSurferAccess().read_ribbon(1).dataobj)
np.median(t1[np.isin(ribbon, (3, 42))])     # cortex, about 2260 ms
np.median(t1[np.isin(ribbon, (2, 41))])     # white matter, about 1330 ms
```

They share world coordinates with the `space-T1w` betas, so resampling them
yourself needs no registration.

```{warning}
Outside the brain these files hold 0, not NaN. Exclude zeros before averaging or
resampling a quantitative map, or values near the edge are pulled towards 0.
```

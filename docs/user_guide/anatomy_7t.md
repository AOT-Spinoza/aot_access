# 7T quantitative anatomy

Every subject has a 7T anatomy session at 0.5 mm: quantitative T1, T2\* and
susceptibility maps, vein and artery masks, and the contrast images they come
from. {class}`~AOTaccess.anatomy_access.AnatomyAccess` reads them by name.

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
| `veins`, `arteries` | binary | vessel masks |

The contrast images (`T1w`, `T2w`, `FLAIR`, `angio`, the four GRE echoes and
others) are in arbitrary units. `inplaneT2` does not exist for sub-001 and
sub-005.

## Combining with FreeSurfer and the functional data

The 7T images are on the grid of the subject's FreeSurfer reconstruction, voxel
for voxel, so the ribbon selects cortex directly:

```python
from AOTaccess.freesurfer_access import FreeSurferAccess

ribbon = np.asarray(FreeSurferAccess().read_ribbon(1).dataobj)
np.median(t1[np.isin(ribbon, (3, 42))])     # cortex, about 2260 ms
np.median(t1[np.isin(ribbon, (2, 41))])     # white matter, about 1330 ms
```

They also share world coordinates with the `space-T1w` betas. Going to the 2.0
or 1.25 mm grid needs resampling but no registration.

```{warning}
Outside the brain these files hold 0, not NaN as the betas do. Exclude zeros
before averaging or resampling a quantitative map, or values near the edge are
pulled towards 0.
```

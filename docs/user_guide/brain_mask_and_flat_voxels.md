# Brain mask and the flat-voxel convention

In the volume, the API returns every voxel-valued result as a flat vector over
the voxels of a per-subject **brain mask**. That is the form encoding and
decoding models want. (Surface and grayordinate data need no mask; see
{doc}`betas`.)

## The brain mask

```python
from AOTaccess.subject import AOTSubject

sub = AOTSubject(1)
mask = sub.get_brain_mask()     # boolean array
mask.shape                      # (69, 81, 86)
sub.get_n_voxels()              # 98137
```

The mask is on the grid of the functional data, so nothing needs resampling. By
default it is FreeSurfer's cortex, slightly dilated. It is anatomical and thus
keeps regions that respond weakly to the videos. Choose another one when you make
the object:

| `default_mask` | What it is | Voxels (sub-001, 2 mm) |
|---|---|---|
| `"cortex_dil"` (default) | dilated FreeSurfer cortex | 98,137 |
| `"cortex"` | FreeSurfer cortex | 61,359 |
| `"cortex_sm"` | smoothed cortex mask above 0.5 | 65,240 |
| `"ncsnr"` or `"r2"` | mean noise ceiling above 0 | 207,474 |

The three cortex masks have **no subcortical voxels**. For the amygdala or the
thalamus use `default_mask="ncsnr"`, or `space="fsLR"`.

The `ncsnr` mask averages the noise-ceiling maps of all sessions and both
directions. Above 0 means every voxel with data, whether it responds reliably or
not. To select reliable voxels, use a higher threshold. Even voxels far from
cortex average about 0.12, so low thresholds remove little:

```python
sub.get_glmsingle_ncsnr_mask(threshold=0.1).sum()     # 190483
sub.get_glmsingle_ncsnr_mask(threshold=0.2).sum()     # 4264
```

{func}`~AOTaccess.brain.compute_brain_mask` makes the same masks without an
`AOTSubject`:

```python
from AOTaccess.brain import compute_brain_mask

compute_brain_mask(1, kind="cortex").sum()      # 61359
```

## A tighter set of voxels

{meth}`~AOTaccess.subject.AOTSubject.get_gray_matter_mask` returns one of the
cortex masks to use as `mask=`. The selection is limited to the brain mask.

```python
sub.get_betas(1, mask=sub.get_gray_matter_mask("cortex")).shape    # (720, 61326)

soft = sub.get_gray_matter_mask("cortex_sm")    # weights from 0 to 1
sub.get_betas(1, mask=soft > 0.5).shape         # (720, 65240)
```

## From voxels back to an image

{meth}`~AOTaccess.subject.AOTSubject.to_nifti` puts a vector back on the grid.
Pass it the selection that the vector came from:

```python
nc = sub.get_noise_ceiling(1)                     # one value per voxel of the mask
sub.to_nifti(nc, "nc.nii.gz")

nc_v1 = sub.get_noise_ceiling(1, roi="V1v")
sub.to_nifti(nc_v1, "nc_v1.nii.gz", roi="V1v")
```

Voxels outside the selection are 0 in the file, so a true 0 and "not selected"
look the same. The surface and CIFTI writers use NaN there.

## Voxel positions

{meth}`~AOTaccess.subject.AOTSubject.get_voxel_coordinates` gives the position of
each voxel in mm. Row *i* belongs to column *i* of `get_betas` with the same
selection:

```python
sub.get_voxel_coordinates(roi="V1v").shape      # (544, 3)
```

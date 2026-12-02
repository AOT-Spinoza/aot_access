# aot_access
API for accessing the AOT data

## Read native-surface single-trial beta weights

`SurfaceBetaAccess` reads the shared 1.25 mm GLMsingle TYPE-D surface-beta
store without modifying it. Session data are raw (not session-z-scored), in
FreeSurfer native vertex order, with all 720 trials including both video
directions. Missing values are NaN; measured zero is retained.

```python
from AOTaccess.surface_beta_access import SurfaceBetaAccess

surface = SurfaceBetaAccess()  # or root_dir='/path/to/store'
betas = surface.read_betas(3, 1, 'lh')  # shape: native vertices x 720
trials = surface.read_trials(3, 1)       # one row per beta frame
manifest = surface.read_manifest(3, 1)
```

The default reader verifies all session product sizes and SHA-256 checksums.
For repeated trusted reads, `SurfaceBetaAccess(verify=False)` avoids rehashing;
it still checks that the session manifest and files exist. `as_proxy=True`
returns a nibabel proxy with shape `(vertices, 1, 1, 720)` for partial reads.
A session without a manifest is incomplete. See the shared store README for the
actual FreeSurfer depth samples and strict validity policy; the MGH affine is
not a representation of surface geometry.

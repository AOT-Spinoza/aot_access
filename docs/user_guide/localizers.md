# Localizers

Besides the main task every subject took part in three mapping experiments:

| Name | What it maps | Session | Responses |
|---|---|---|---|
| `floc` | category selectivity: 12 categories, 15 clips each, shown twice | `ses-fLocDur` | 360 single trials |
| `time` | event duration: a texture shown for 25 to 750 ms, 30 trials for each of 10 durations | `ses-fLocDur` | 300 single trials |
| `prf` | population receptive fields | `ses-pRF` | time courses of 10 runs |

`floc` and `time` runs alternated in one session.
{class}`~AOTaccess.localizer_access.LocalizerAccess` reads all three:

```python
from AOTaccess.localizer_access import LocalizerAccess

la = LocalizerAccess()
la.localizers()            # ['floc', 'prf', 'time']
la.conditions("floc")
# ['adult', 'child', 'body', 'hand', 'leg', 'corridor', 'house', 'car',
#  'instrument', 'word', 'number', 'scrambled']
la.models("prf")           # ['gauss', 'dog', 'norm']
```

## Maps

`read_map` returns one volume in the grid of the `T1w` betas, so ROI masks apply
without resampling. `maps` lists what exists.

```python
from AOTaccess.roi_access import ROIAccess

faces = la.read_map("floc", 1, "facesVsOthers")                    # t-values
effect = la.read_map("floc", 1, "facesVsOthers", stat="effect")    # % signal change
ecc = la.read_map("prf", 1, "ecc", model="norm")                   # eccentricity
faces.shape                                                        # (69, 81, 86)

v1 = ROIAccess().read_mask(1, "V1v")
faces[v1].shape                                                    # (572,)
```

| Localizer | Maps | Choices |
|---|---|---|
| `floc` | `faces`, `bodies`, `places`, `objects` or `characters` followed by `VsBaseline`, `VsScrambled` or `VsOthers`; each category `VsBaseline` | `stat="t"` (default), `"effect"`, `"se"` |
| `time` | each duration and `all` `VsBaseline`, `logDurationSlope`, `logDurationCurvature`, `durationCurveReliability` | the same |
| `prf` | `ecc`, `polar`, `x`, `y`, `prf_size`, `prf_ampl`, `r2`, `noiseceiling`, surround and HRF parameters | `model="gauss"` (default), `"dog"`, `"norm"` |

Every map exists at both voxel sizes; choose with `resolution="1p25mm"`. The
t-values treat trials as the unit and are meant for drawing regions, not for
inference. Voxels outside the analysed mask are 0 in the `floc` and `time` maps.

An unknown map or keyword, or a parameter that the chosen model does not have,
raises a `ValueError` that lists the options. A file that is missing raises
{class}`~AOTaccess.errors.DataNotFoundError` with its full path.

## Single trials

`read_trials` and `read_betas` belong together: row *i* of the table is row *i*
of the betas, in both spaces.

```python
import numpy as np

trials = la.read_trials("floc", 1)
betas = la.read_betas("floc", 1, structure="cortex", hemi="L")
betas.shape                                         # (360, 54216)

is_face = (trials.domain == "faces").to_numpy()
np.median(betas[is_face], axis=0).shape             # (54216,)

la.read_betas("floc", 1, mean=True).shape           # (12, 170494), rows as in conditions()
la.read_betas("time", 1, space="T1w").shape         # (300, 69, 81, 86)
```

`space="fsLR"` is the default here; `structure` and `hemi` work as described in
{doc}`betas`. Values are percent signal change against the blank baseline and
are not z-scored.

```{warning}
One or two in a thousand voxels hold impossible responses, above 100 %, because
their model fit failed. They are passed on as stored. Use medians, or leave such
locations out.
```

`GLMSingleAccess.read_condition_betas` reads trials from the same session too,
but those are z-scored over all 660 trials of both experiments. Zero is then the
mean of the session and not the baseline.

## Is a duration response reliable?

`durationCurveReliability` correlates the duration curve of one half of the
trials with that of the other half. `reliability_null` gives the chance level of
that correlation for the same subject, from shuffled duration labels:

```python
reliability = la.read_map("time", 1, "durationCurveReliability")
chance = la.reliability_null("time", 1)
round(chance["p95"], 3)                             # 0.368
reliable = reliability > chance["p95"]              # above 95 % of the chance values
```

## pRF time courses and fits

```python
data, seconds = la.read_timeseries("prf", 1, structure="cortex")
data.shape                                          # (340, 108441)
seconds[:3]                                         # [0. , 0.9, 1.8]
```

This is the median over the ten runs, to which the models were fitted; `run=3`
reads one run. **The baseline is 100, not 0**: 101 is one percent above it.

{class}`~AOTaccess.prf_access.PrfAccess` adds shortcuts for the fits: masking by
explained variance, parameter tables, predictions and residuals.

```python
from AOTaccess.prf_access import PrfAccess

prf = PrfAccess()
size = prf.read_param(1, "prf_size", model="norm", mask=True, mask_r2_threshold=0.1)
np.isfinite(size[v1]).sum()                         # 403 of the 572 voxels

half = prf.read_param(1, "ecc", runpart="firsthalf")
cv = prf.read_param(1, "r2", runpart="cv")          # cross-validated; r2 only
```

`read_param` uses the Gaussian model unless told otherwise, while the named
readers such as `read_eccentricity` use `norm`. Pass `model` to be sure. The
cross-validated r² is negative where the model does not fit.

## The files

{meth}`~AOTaccess.localizer_access.LocalizerAccess.map_path` and
{meth}`~AOTaccess.localizer_access.LocalizerAccess.cifti_path` return paths
instead of data, for use in other software:

```python
la.cifti_path("floc", 1, "conditionmeans").name
# 'sub-001_ses-fLocDur_task-fLoc_space-fsLR_den-170k_desc-conditionmeans_bold.dscalar.nii'
```

Each localizer describes itself in `derivatives/localizers/<name>/manifest.yaml`,
and `LocalizerAccess` reads the names of maps, models and files from there; see
{doc}`../reference/manifest_schemas`.

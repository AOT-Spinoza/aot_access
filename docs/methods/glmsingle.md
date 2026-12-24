# GLMsingle modelling

```{admonition} Authoring TODO
:class: note
Lab-authored. Describe how the single-trial GLM was fitted: HRF library, number
of noise components, ridge fractions, and whatever differs from the defaults.
```

## The fits

Each session was fitted by itself, at 2.0 and at 1.25 mm. GLMsingle gives four
models of growing complexity:

| Model | Adds |
|---|---|
| `TYPEA_ONOFF` | one response for all trials |
| `TYPEB_FITHRF` | an HRF fitted per voxel |
| `TYPEC_FITHRF_GLMDENOISE` | noise regressors from the data |
| `TYPED_FITHRF_GLMDENOISE_RR` | ridge regression; the model used everywhere else |

## The products

| Store in `derivatives/glmsingle/` | Content | Values |
|---|---|---|
| `per_session/` | all trials of a session, volumes, with R², HRF index, noise ceiling and other maps | percent signal change; z-scored in `betasmdzscore` |
| `per_video/` | the same trials, one file per video and direction, two viewings each | z-scored over the session |
| `surface/fsnative_*/` | all trials on the subject's own surfaces | percent signal change |
| `cifti/` | all trials in HCP grayordinates, 170k | percent signal change |

The surface and CIFTI betas were sampled from the 1.25 mm volumes of the last
model. On the surfaces a value is the mean over ten depths of the cortical
ribbon. The CIFTI files have the 59k surfaces without the medial wall and the
subcortical voxels at 1.6 mm in the MNI152NLin6Asym template, in the order that
HCP uses for its 7T data. Subjects were aligned by cortical folding, not by HCP's
functional alignment (MSMAll).

How to read them is described in {doc}`../user_guide/betas`. Single maps, such as
the R² or the HRF index, are read with
{meth}`~AOTaccess.subject.AOTSubject.read_glmsingle_output`, and
{meth}`~AOTaccess.subject.AOTSubject.available_glmsingle_outputs` lists them.

## Localizer sessions

`ses-fLocDur` was fitted in the same way, with the trials of both experiments
together. `ses-pRF` has no single trials; see {doc}`localizers`.

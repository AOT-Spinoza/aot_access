# Preprocessing

```{admonition} Authoring TODO
:class: note
Lab-authored. Describe the `aot_prep` pipeline that produces the
preprocessed BOLD volumes consumed by GLMsingle and the localizer fits.
```

## Pipeline overview

- NORDIC denoising (`rec-nordicstc`).
- Motion correction, slice-timing correction (`stc`).
- Field-map / topup distortion correction.
- Co-registration to the subject's T1w native space.
- Resampling to the EPI grids (`space-T1w_res-1p25mm`, `space-T1w_res-2p0mm`).

## Outputs in `derivatives/aot_prep/`

```text
sub-XXX/ses-NN/func/
  sub-XXX_ses-NN_task-AOT_rec-nordicstc_run-NN_part-mag_bold_space-T1w_res-1p25mm.nii.gz
  sub-XXX_ses-NN_task-AOT_rec-nordicstc_run-NN_part-mag_bold_space-T1w_res-2p0mm.nii.gz
sub-XXX/ses-NN/anat/    # in-plane anatomy of the session
```

The motion, distortion and registration transforms are in
`derivatives/transforms/`.

## Quality control

```{admonition} Authoring TODO
:class: note
Describe how the runs were checked and which were excluded.
```

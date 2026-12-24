# Localizers

```{admonition} Authoring TODO
:class: note
Lab-authored. Describe the stimuli, the timing and the tasks.
```

Reading the results is described in {doc}`../user_guide/localizers`.

## Category localizer (`floc`)

- Session `ses-fLocDur`, five runs.
- A video version of the fLoc localizer (Stigliani et al., 2015): 12 categories,
  15 clips of 2.5 s each, every clip shown twice.
- Single-trial responses from GLMsingle, then one mean per category and voxel.
  Contrasts are differences of these means. Categories are pooled into faces,
  bodies, places, objects and characters.

## Duration mapper (`time`)

- Session `ses-fLocDur`, five runs, alternating with the category localizer.
- A contour texture flashed for one of ten durations from 25 to 750 ms, in the
  style of Harvey et al. (2020), 30 trials each.
- The same kind of contrasts, the slope and curvature of the response over the
  logarithm of duration, and the split-half reliability of the duration curve.

## pRF mapping (`prf`)

- Session `ses-pRF`, ten runs of 340 volumes at 0.9 s.
- The models were fitted with `braincoder` to the median over the runs: a
  Gaussian (`gauss`), a difference of Gaussians (`dog`) and divisive
  normalization (`norm`).

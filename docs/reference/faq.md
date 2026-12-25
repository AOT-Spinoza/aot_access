# FAQ

## Where are the data?

On the lab's cluster; the paths are in `AOTaccess/settings.yml`. For a copy use
`Config(root_dir=...)`. See {doc}`../user_guide/config_and_paths`.

## Which row of the betas is which trial?

Row *i* has `beta_index == i` in `trial_table()`, within its session and in every
space. See {doc}`../user_guide/betas`.

## Why are there two betas per video?

Each video was shown twice in each direction. The two viewings are `rep` 0 and 1,
and both are in the same session, as are the two viewings in the other
direction.

## Are the betas z-scored?

`get_betas` returns percent signal change. `get_run_betas` and `get_video_betas`
return values z-scored over the session unless you pass `zscore=False`.

## Why is the subject's volume called T1w and not fsnative?

`fsnative` is the name of a surface space. The volume is `T1w`, as in BIDS and
fMRIPrep. Only the ROI library calls its folder `fsnative_volume`; those masks
are on the grid of the `T1w` betas.

## Is there a version at the acquired resolution?

Only the raw data in `bids/aot`, with voxels of about 1.7 mm. Preprocessing
resampled them to 2.0 and to 1.25 mm. The 1.25 mm data are smoother, not finer.

## Can I use ROIs with the fsLR betas?

Yes: `sub.get_betas(1, space="fsLR", roi="V1v")`, with every atlas except
`fs_aseg`. The labels are the subject's own. For subcortical regions use
`structure`. See {doc}`../user_guide/rois_and_groupings`.

## Why does an ROI raise EmptyROIError?

The ROI has no voxels in the space and resolution you asked for. The message
gives the reason; see {doc}`../user_guide/rois_and_groupings`.

## How do I know what exists?

Ask {mod}`AOTaccess.discovery`; see {doc}`../user_guide/discovery`. What is known
to be missing is listed by the coverage check; see {doc}`maintenance`.

## How do I add a localizer, an atlas or a store?

A localizer or an atlas is declared in its manifest and needs no code in the
readers; see {doc}`manifest_schemas`. New files must be known to the release
rules and the coverage check, and a new store needs a few more entries; see
{doc}`maintenance`.

## What does `_temp_` mean in a method name?

An experimental reader with fixed paths to unfinished data. It may stop working
at any time. Use the methods without the prefix.

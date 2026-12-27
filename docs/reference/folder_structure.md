# Folder structure

What lies where under the dataset root. `NN` stands for a session or run, `RES`
for `2p0mm` or `1p25mm`. File names are explained in
{doc}`../user_guide/naming_conventions`.

## `bids/aot/` — raw data

```text
sub-XXX/
  ses-01 ... ses-12/       # main task
    func/                  # BOLD, *_events.tsv, eye tracking, physiology
    fmap/, anat/           # field maps; in-plane anatomy
    beh/                   # memory task
  ses-pRF/, ses-fLocDur/   # localizer sessions
  ses-3Tanat/, ses-AOTanat/   # anatomy at 3T and at 7T
```

## `derivatives/aot_prep/` — preprocessed BOLD

```text
sub-XXX/ses-NN/
  func/  sub-XXX_ses-NN_task-AOT_rec-nordicstc_run-NN_part-mag_bold_space-T1w_res-RES.nii.gz
  anat/  # in-plane anatomy of the session
```

## `derivatives/glmsingle/` — single-trial responses

```text
per_session/                                    # volumes, one file per session
  design/design_sub_01_ses_01_run_01.npy        # what GLMsingle was given
  sub-XXX/ses-NN/space-T1w_res-RES/
    sub-XXX_ses-NN_space-T1w_res-RES_model-TYPE{A,B,C,D}_desc-{betasmd,R2,noiseceiling_dir-fw,...}.nii.gz
per_video/sub-XXX/space-T1w_res-RES/            # volumes, one file per video; z-scored
  {fw,rv}/  sub-XXX_space-T1w_res-RES_model-TYPED_desc-0001betaszscore.nii.gz
  {fLoc,Dur}/, condition_map.tsv                # conditions of ses-fLocDur
surface/fsnative_*/sub-XXX/ses-NN/              # fsnative
  {lh,rh}.betas.mgh, trials.tsv, manifest.json
cifti/sub-XXX/ses-NN/func/                      # fsLR
  sub-XXX_ses-NN_task-AOT_space-fsLR_den-170k_desc-betas_bold.dscalar.nii
  sub-XXX_ses-NN_task-AOT_desc-betas_trials.tsv
```

## `derivatives/localizers/` — mapping experiments

```text
{floc,time}/
  manifest.yaml, README.md
  sub-XXX/design/*_trials.tsv
  sub-XXX/space-T1w/res-RES/{statmaps,betaseries,masks}/     # time also: reliability/
prf/
  manifest.yaml
  sub-XXX/design/
  sub-XXX/space-T1w/res-RES/
    fits/{parameter_volumes,parameter_tables,predictions,residuals}/
    noise_ceiling/, preprocessing/{psc,filtered,summaries}/
cifti/sub-XXX/{ses-fLocDur,ses-pRF}/func/                    # fsLR, all three localizers
```

## `derivatives/roi/` — ROI library

```text
MANIFEST.yaml                                   # declares everything below
README.md, index.tsv, SHA256SUMS                # index.tsv: one row per data file
dataset_description.json
sub-XXX/
  fsnative/atlas-NAME/{labels,annot}/           # surface labels
  fsnative_volume/atlas-NAME/res-RES/cons-LEVEL/   # masks on the grid of the T1w betas
  mni_volume/atlas-NAME/res-1p6mm/cons-LEVEL/   # the same regions in MNI152NLin6Asym
  cifti/atlas-NAME/sub-XXX_space-fsLR_den-170k_atlas-NAME_dlabel.nii   # labels for the fsLR betas
  qc/                                           # pictures for checking
group/
  mni_volume/, fsaverage/                       # probability and majority maps
  cifti/atlas-NAME/group_space-fsLR{32k,170k}_atlas-NAME_dlabel.nii
  qc/
```

## `derivatives/eyetracking/` — gaze in the main task

```text
trials.tsv, qc_runs.tsv, manifest.yaml, README.md
sub-XXX/ses-NN/
  sub-XXX_ses-NN_task-AOT_run-NN_desc-samples_eyetrack.h5
  sub-XXX_ses-NN_task-AOT_run-NN_desc-{events,trials}_eyetrack.tsv
  sub-XXX_ses-NN_task-AOT_run-NN_desc-qc_eyetrack.json
```

## `derivatives/physio/` — heart rate and breathing

```text
trials.tsv, qc_runs.tsv, README.md              # each table with a .json that explains its columns
desc-{beats,breaths}_physio.json                # the columns of the lists below
sub-XXX/ses-{NN,pRF,fLocDur}/
  sub-XXX_ses-SES_task-TASK_run-NN_recording-pulsebelt_physio.{tsv.gz,json}
  sub-XXX_ses-SES_task-TASK_run-NN_desc-{beats,breaths}_physio.tsv
```

## `derivatives/stimuli/` — videos and what is known about them

```text
rescaled_final/NNNN_{fw,rv}.mp4                 # the videos as shown
pictures/NNNN_{fw,rv}.png                       # stills
annotations/NNNN_{fw,rv}.mp4/
  behavior/online_behavior.yaml                 # direction judgements of online observers
  behavior_sdt/behavior_sdt.yaml                # their sensitivity and bias
  behavior_sdt_confidence/behavior_sdt_confidence.yaml   # the same, using their confidence too
  motion_energy/{display,source_16hz,source_32hz}/   # .h5, some also .npy
  qwen_description/, qwen_embedding/, sbert_embeddings/, captioning/
  action_classification/, action_detection/, keypoints/
  object_detection/, instance_segmentation/, semantic_segmentation/, depth_estimation/
annotations/manifest/                           # tables over all videos
  online_behavior.tsv                           # one row per video and direction
  behavior_sdt.tsv, behavior_sdt.yml            # one row per video; not in the dataset yet
  behavior_sdt_confidence.{tsv,yml}             # one row per video, and how it was made
  qwen_{description,embedding}.yml              # how these were made
  moten_filter_info_{display,source_16,source_32}.yml   # motion-energy filters
```

The text descriptions and their embeddings exist for the `fw` videos only.

## Anatomy

```text
derivatives/anat-3T/sub-XXX/fiducial/res-RES/   # T1w, T2w and cortex masks on the grid of the betas
  sub-XXX_ses-3Tanat_T1w_FS_T2BM_crop_resampled.nii.gz
  sub-XXX_FScortexGM{,_dil,_sm}_T2BM_crop_resampled.nii.gz
derivatives/anat-7T/                            # quantitative maps
  README.md                                     # about the resampled files; being added
  sub-XXX/
    {T1,T2,qsm,tof,artifact_corrected_raw}/     # one 0.5 mm grid per subject
    res-RES/                                    # on the grid of the betas; being added
      sub-XXX_ses-AOTanat_acq-mp2rageUP_space-3T_res-RES_T1map.{nii.gz,json}
    fsnative/                                   # on the surface, 10 depths; being added
      sub-XXX_ses-AOTanat_acq-mp2rageUP_hemi-{L,R}_space-fsnative_desc-equivol10_T1map.{func.gii,json}
derivatives/freesurfer_AOT/sub-XXX/             # FreeSurfer reconstruction
derivatives/pycortex/db/sub-XXX/                # the same surfaces for pycortex
derivatives/transforms/sub-XXX/                 # registrations
  ses-NN/{anat,fmap,func,session}/, MNI/
  ses-AOTanat/anat/                             # 7T to 3T anatomy
```

See {doc}`../user_guide/anatomy_7t`, {doc}`../user_guide/freesurfer` and
{doc}`../user_guide/brain_mask_and_flat_voxels`.

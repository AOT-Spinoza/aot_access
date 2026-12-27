"""What the dataset should hold, next to what is there.

Run ``python -m AOTaccess.coverage`` to check the dataset, for example after
data were added, moved or cleaned up. It prints three things:

* a table of files expected and found, per store and kind of file;
* the gaps: expected files that are missing. Gaps that are understood are listed
  in :data:`KNOWN_GAPS` with the reason, and only the others count as an error;
* unknown entries: files and folders at the top of a store that nobody described
  in :data:`KNOWN_ENTRIES`, which is how newly added data gets noticed.

The table does not cover every file. What it leaves out is listed in
:data:`NOT_CHECKED`.

What is expected is written down here, from the design of the study and the
naming of the pipelines. It is never derived from the files on disk. The
question what may be *published* is answered elsewhere, by
:mod:`AOTaccess.release`.
"""

import argparse
import os
import sys
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fnmatch import fnmatchcase
from itertools import product
from typing import Optional, Tuple, Union

import pandas as pd

from AOTaccess.config import Config
from AOTaccess.errors import AOTAccessError
from AOTaccess.naming import fmt_ses, fmt_sub

# --------------------------------------------------------------------------
# the design of the study
# --------------------------------------------------------------------------

SUBJECTS = tuple(range(1, 9))
SESSIONS = tuple(range(1, 13))                      # main task
RUNS = tuple(f"{r:02d}" for r in range(1, 11))      # main task and pRF
LOCALIZER_RUNS = RUNS[:5]                           # fLoc and Dur, in ses-fLocDur
#: (session, task, runs) of all functional scans.
SCANS = tuple((ses, "AOT", RUNS) for ses in SESSIONS) + (
    ("pRF", "pRF", RUNS),
    ("fLocDur", "fLoc", LOCALIZER_RUNS),
    ("fLocDur", "Dur", LOCALIZER_RUNS),
)
VOLUMES = {"AOT": 370, "pRF": 340, "fLoc": 370, "Dur": 370}   # per run
#: These subjects also have a second pRF session, ses-pRF1p6. Only BIDS holds it.
SECOND_PRF_SESSION = (3, 7)
#: Early sessions, whose sbref images do not name the phase-encoding direction.
SBREF_WITHOUT_DIRECTION = {1: tuple(range(1, 11)), 2: tuple(range(1, 10)) + ("pRF",),
                           3: (1, 2, "pRF", "pRF1p6")}
RESOLUTIONS = ("2p0mm", "1p25mm")
HEMIS = ("lh", "rh")
VIDEOS = tuple(f"{v:04d}" for v in range(1, 2180))
#: Template and resolution of the ROI volumes in MNI space.
MNI_TEMPLATE, MNI_RESOLUTION = "MNI152NLin6Asym", "1p6mm"
#: Clips one subject saw (the other 19 differ per subject), each in both directions.
VIDEOS_PER_SUBJECT = 2160

#: The versions of a raw run in BIDS.
BOLD_VARIANTS = ("rec-nordicstc_run-{run}_part-mag", "rec-nonnordicstc_run-{run}_part-mag",
                 "rec-nordic_run-{run}_part-mag", "rec-original_run-{run}_part-mag",
                 "rec-original_run-{run}_part-phase")

#: GLMsingle maps per model type (B fits the HRF, C adds GLMdenoise, D adds ridge).
GLMSINGLE_MAPS = {
    "A": "betasmd meanvol onoffR2",
    "B": "FitHRFR2 HRFindex HRFindexrun R2 R2run betasmd meanvol",
    "C": "HRFindex HRFindexrun R2 R2run betasmd glmbadness meanvol noisepool pcvoxels",
    "D": "FRACvalue HRFindex HRFindexrun R2 R2run betasmd betasmdzscore glmbadness meanvol "
         "noisepool pcvoxels rrbadness scaleoffset",
}
#: Only for the main task, which repeats every clip.
NOISE_CEILINGS = ("noiseceiling_dir-fw", "noiseceiling_dir-rv")

PRF_PARAMETERS = {
    "gauss": "bold_bsl ecc hrf_delay hrf_disp polar prf_ampl prf_size r2 x y",
    "dog": "bold_bsl ecc hrf_delay hrf_disp polar prf_ampl prf_size r2 x y "
           "srf_amplitude srf_size surr_ampl surr_size",
    "norm": "bold_bsl ecc hrf_delay hrf_disp polar prf_ampl prf_size r2 x y "
            "srf_amplitude srf_size surr_ampl surr_size BDratio neur_bsl surr_bsl",
}
FLOC_CATEGORIES = ("adult", "body", "car", "child", "corridor", "hand", "house",
                   "instrument", "leg", "number", "scrambled", "word")
FLOC_CLIPS = 15 * len(FLOC_CATEGORIES)               # with a beta map of their own
FLOC_DOMAINS = ("bodies", "characters", "faces", "objects", "places")
FLOC_CONTRASTS = tuple(f"{c}VsBaseline" for c in FLOC_CATEGORIES + FLOC_DOMAINS) + tuple(
    f"{d}Vs{other}" for d in FLOC_DOMAINS for other in ("Others", "Scrambled"))
DURATIONS = tuple(f"dur{ms:03d}ms" for ms in (25, 50, 75, 100, 125, 175, 250, 350, 525, 750))
DURATION_CONTRASTS = tuple(f"{d}VsBaseline" for d in ("all",) + DURATIONS) + (
    "logDurationSlope", "logDurationCurvature")

#: Files of FreeSurfer's recon-all; the first two and the last are per hemisphere.
FREESURFER_SURFACES = ("white pial pial.T1 pial.T2 orig smoothwm inflated sphere sphere.reg curv curv.pial "
                       "avg_curv sulc thickness area area.mid area.pial volume jacobian_white w-g.pct.mgh")
FREESURFER_LABELS = ("aparc.annot aparc.DKTatlas.annot aparc.a2009s.annot BA_exvivo.annot "
                     "BA_exvivo.thresh.annot mpm.vpnl.annot cortex.label cortex+hipamyg.label")
FREESURFER_VOLUMES = ("orig/001 orig/T2raw rawavg orig orig_nu nu T1 T2 T2.norm T2.prenorm norm brainmask "
                      "brain brain.finalsurfs brain.finalsurfs.manedit antsdn.brain wm filled "
                      "aseg.auto aseg.presurf aseg aparc+aseg aparc.DKTatlas+aseg aparc.a2009s+aseg wmparc "
                      "ribbon lh.ribbon rh.ribbon")
FREESURFER_STATS = "aparc aparc.DKTatlas aparc.a2009s aparc.pial BA_exvivo BA_exvivo.thresh curv w-g.pct"

PUBLISHED_ATLASES = ("wang_2015", "glasser_2016", "rosenke_2021")
#: Number of ROIs of each surface atlas (left hemisphere, right hemisphere, names in all).
SURFACE_ATLASES = {"wang_2015": (25, 25, 25), "glasser_2016": (180, 180, 360),
                   "rosenke_2021": (17, 16, 18), "fs_aparc_dk": (35, 35, 35),
                   "fs_aparc_dkt": (35, 35, 35), "fs_aparc_a2009s": (75, 75, 75)}
ROI_CONSTRAINTS = ("balanced", "liberal", "strict", "thick", "pyc_nearest", "pyc_trilinear",
                   "pyc_line_nearest", "pyc_line_trilinear")
ASEG_ROIS = 44
#: Subjects with one ROI less, because FreeSurfer found no non_WM_hypointensities.
WITHOUT_HYPOINTENSITIES = (3, 4, 5, 6, 8)


# --------------------------------------------------------------------------
# what is known to be missing
# --------------------------------------------------------------------------

#: ``kind`` and ``files`` (file names) are patterns; ``subject`` and ``session``
#: are as in the table (``None`` for files that belong to no subject or session).
KnownGap = namedtuple("KnownGap", ["store", "kind", "subject", "session", "files", "reason"])

_NO_PHYSIOLOGY = "no physiology log in BIDS for this scan session"
_SECOND_SCAN = "the run was scanned twice; this file of the second scan is not in BIDS"
_NOT_RECORDED = "pulse and breathing were not recorded in this session"

KNOWN_GAPS = (
    KnownGap("eyetracking", "runs", 6, 9, "*_run-02_*",
             "never converted; its recording is in BIDS (cause unknown)"),
    KnownGap("physio", "runs", 3, 6, "*", _NOT_RECORDED),
    KnownGap("physio", "runs", 6, 7, "*_run-0?_*", "recorded for run 10 only"),
    KnownGap("physio", "runs", 7, 11, "*", _NOT_RECORDED),
    KnownGap("physio", "runs", 8, 2, "*", _NOT_RECORDED),
    KnownGap("physio", "localizer runs", 3, "fLocDur", "*", _NOT_RECORDED),
    KnownGap("bids", "eyetracking", 3, "pRF", "*_eyetrack.edf", "in BIDS for runs 01 and 02 only"),
    KnownGap("bids", "eyetracking", 3, "pRF1p6", "*_eyetrack.edf", "in BIDS for runs 01 and 02 only"),
    KnownGap("bids", "design", 4, 1, "*_run-0[12]_log.txt", _SECOND_SCAN),
    KnownGap("bids", "design", 4, 1, "*_run-0[12]_frames.pdf", _SECOND_SCAN),
    KnownGap("bids", "sbref", 1, 1, "*", "not in BIDS"),
    KnownGap("bids", "memory task eyetracking", 1, 1, "*", "not in BIDS"),
    KnownGap("bids", "physiology*", 3, 6, "*", _NO_PHYSIOLOGY),
    KnownGap("bids", "physiology*", 3, "fLocDur", "*", _NO_PHYSIOLOGY),
    KnownGap("bids", "physiology*", 6, 7, "*", "present for run 10 only"),
    KnownGap("bids", "physiology*", 7, 11, "*", _NO_PHYSIOLOGY),
    KnownGap("bids", "physiology*", 8, 2, "*", _NO_PHYSIOLOGY),
    KnownGap("bids", "field maps", 4, 1, "*_run-0[25]_epi.json",
             "the images are there, these sidecars are not"),
    KnownGap("bids", "field maps", 3, "pRF1p6", "*_epi.json", "the images are there, the sidecars are not"),
    KnownGap("bids", "field maps", 7, "pRF1p6", "*_epi.json", "the images are there, the sidecars are not"),
    KnownGap("bids", "3T anatomy", 3, "3Tanat", "*_run-06_T1w.nii.gz", "five T1w runs instead of six"),
    KnownGap("bids", "3T anatomy", 3, "3Tanat", "*_FLAIR.nii.gz", "there, but named run-01_FLAIR"),
    KnownGap("bids", "7T anatomy", 1, "AOTanat", "*_acq-GRE_inplaneT2.nii.gz", "not in BIDS"),
    KnownGap("bids", "7T anatomy", 5, "AOTanat", "*_acq-GRE_inplaneT2.nii.gz", "not in BIDS"),
    KnownGap("anatomy_7t", "images", 1, None, "*_acq-GRE_space-3T_inplaneT2.nii.gz", "not in BIDS either"),
    KnownGap("anatomy_7t", "images", 5, None, "*_acq-GRE_space-3T_inplaneT2.nii.gz", "not in BIDS either"),
    KnownGap("transforms", "7T anatomy", 1, "AOTanat", "*_acq-GRE_*", "the image is not in BIDS"),
    KnownGap("transforms", "7T anatomy", 5, "AOTanat", "*_acq-GRE_*", "the image is not in BIDS"),
    KnownGap("video_annotations", "semantic segmentation", None, None, "0656_rv_*", "not there (cause unknown)"),
    KnownGap("video_annotations", "semantic segmentation", None, None, "1555_rv_*", "not there (cause unknown)"),
    KnownGap("video_annotations", "tables", None, None, "behavior_sdt.*",
             "made, but not yet copied into the dataset (December 2026)"),
)


#: What no row of the table covers. Printed under the table.
NOT_CHECKED = """\
Not checked (if one of these files is lost, this report does not show it)
  bids               ses-anat; resting-state runs and field maps of ses-AOTanat; sidecars of the anatomy
  anatomy            the ses-AOTanat images of sub-001 to sub-003
  freesurfer         intermediate files, transforms, colour tables and fsaverage
  pycortex           colour maps, fsaverage, and the caches made for the web viewer
  glmsingle          figures and the records of the runs
  video_annotations  second formats of the same data, such as the .npy and .mp4 files
  all but roi        README files, checksums and other records"""


# --------------------------------------------------------------------------
# what is known to exist at the top of each store
# --------------------------------------------------------------------------

_COHORT = " ".join(f"sub-{fmt_sub(s)}" for s in SUBJECTS)
_MAIN = " ".join(f"ses-{fmt_ses(s)}" for s in SESSIONS)

#: ``(store, folder in the store)`` -> names or patterns, separated by spaces.
#: ``{sub}`` is every subject. Hidden files are ignored. An entry here only says
#: that somebody knows what it is; it does not have to exist.
KNOWN_ENTRIES = {
    ("dataset", ""): "analysis_views bids derivatives private sourcedata temp",
    ("dataset", "bids"): "aot bidsfilter.json bidsfilter_nonnordic.json",
    ("dataset", "derivatives"):
        "DLoutputs QA_display anat-3T anat-7T aot_prep atlases eyetracking freesurfer_AOT "
        "glmsingle localizers logs mriqc physio pycortex roi scan_logs stimuli transforms",
    ("dataset", "derivatives/stimuli"):
        "HCPmovies annotations cut derived fLOC_vid floc_vid_final other_expt_images pictures "
        "raw rescaled_final rescaled_final_explodes textures",
    # sub-044 to sub-099 are pilots
    ("bids", ""): f"{_COHORT} sub-0[4-9]? README* CHANGES LICENSE participants.* "
                  "dataset_description.json task-*.json dir-*.json acq-*.json",
    ("bids", "sub-{sub}"): f"{_MAIN} ses-fLocDur ses-pRF ses-pRF1p6 ses-3Tanat ses-3TanatBK "
                           "ses-AOTanat ses-anat",
    ("preproced", ""): f"{_COHORT} grad_nlin",
    ("preproced", "sub-{sub}"): f"{_MAIN} ses-fLocDur ses-pRF",
    ("glmsingle", ""): "per_session per_video cifti surface *.md correction_manifest_*.json",
    ("glmsingle", "per_session"): f"{_COHORT} design",
    ("glmsingle", "per_session/sub-{sub}"): f"{_MAIN} ses-fLocDur",
    ("glmsingle", "per_video"): _COHORT,
    ("glmsingle", "per_video/sub-{sub}"): "space-T1w_res-2p0mm space-T1w_res-1p25mm",
    ("glmsingle", "surface"): "fsnative_res-1p25mm_projfrac-avg-0-1-0p1_trilinear_v1 fsLR_den-59k_*",
    ("glmsingle", "cifti"): f"{_COHORT} README.md dataset_complete.json dataset_description.json",
    ("anatomy", ""): _COHORT,
    ("anatomy_7t", ""): f"{_COHORT} README.md",
    ("freesurfer", ""): f"{_COHORT} fsaverage",
    ("pycortex", ""): "colormaps db l32_cache_rebuild_receipt_*.json",
    ("pycortex", "db"): f"{_COHORT} fsaverage hcp_999999 hcp_999999_avg",
    ("transforms", ""): _COHORT,
    ("transforms", "sub-{sub}"): f"{_MAIN} ses-fLocDur ses-pRF ses-AOTanat MNI",
    ("roi", ""): f"{_COHORT} group MANIFEST.yaml README.md SHA256SUMS dataset_description.json "
                 "index.tsv _resources _logs _pycortex_cache _backup_*",
    ("roi", "group"): "cifti fsaverage mni_volume qc",
    ("roi", "sub-{sub}"): "cifti fsnative fsnative_volume mni_volume qc",
    ("localizers", ""): "prf floc time cifti prf_bu",
    ("eyetracking", ""): f"{_COHORT} README.md dataset_description.json manifest.yaml "
                         "trials.tsv qc_runs.tsv",
    ("physio", ""): f"{_COHORT} README.md dataset_description.json sha256.txt trials.tsv trials.json "
                    "qc_runs.tsv qc_runs.json desc-beats_physio.json desc-breaths_physio.json",
    ("video_annotations", ""): "manifest ????_fw.mp4 ????_rv.mp4",
    ("video_annotations", "manifest"):
        "DATASET_VERSIONS.yaml DEPRECATED.md online_behavior.tsv behavior_sdt.tsv behavior_sdt.yml "
        "behavior_sdt_confidence.tsv behavior_sdt_confidence.yml "
        "qwen_description.yml qwen_embedding.yml moten_filter_info_*.yml",
}


# --------------------------------------------------------------------------
# the expected files
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Expected:
    """Files of one kind that belong together: one row of the table.

    ``files`` are paths in the store. ``counted`` are ``(folder, ending, n)``
    for files whose exact names carry no meaning or differ between subjects:
    ``n`` files with this ending (or one of these) are expected in the folder.
    """

    store: str
    kind: str
    subject: Optional[int] = None
    session: Union[int, str, None] = None
    files: Tuple[str, ...] = ()
    counted: Tuple[Tuple[str, Union[str, Tuple[str, ...]], int], ...] = ()
    any_case: bool = False      # upper and lower case are the same in file names


def _fill(template, **choices):
    """``template`` filled with every combination of the choices."""
    return tuple(
        template.format(**dict(zip(choices, values))) for values in product(*choices.values())
    )


def _bids():
    for s in SUBJECTS:
        sub = f"sub-{fmt_sub(s)}"
        second_prf = (("pRF1p6", "pRF", RUNS),) if s in SECOND_PRF_SESSION else ()
        for ses, task, runs in SCANS + second_prf:
            func = f"{sub}/ses-{fmt_ses(ses)}/func/{sub}_ses-{fmt_ses(ses)}_task-{task}_"
            label = f" {task}" if ses == "fLocDur" else ""
            variants = _fill("{v}_bold.{ext}", v=BOLD_VARIANTS, ext=("nii.gz", "json"))
            yield Expected("bids", "BOLD" + label, s, ses,
                           tuple(func + v.format(run=r) for r in runs for v in variants))
            records = ["events.tsv", "expsettings.yml"]
            if task == "pRF":
                records += ["responses.tsv", "apertures.h5", "seqtiming.h5"]
            else:
                records += ["log.txt", "frames.pdf"]
            if ses == "fLocDur":
                records += ["fix_events.tsv", "fix_switches.tsv", "fix_event_times.tsv"]
            if task == "Dur":
                records += ["metadata.json"]
            yield Expected("bids", "design" + label, s, ses,
                           _fill(func + "run-{run}_{what}", run=runs, what=records))
            yield Expected("bids", "eyetracking" + label, s, ses,
                           _fill(func + "run-{run}_eyetrack.edf", run=runs))
            yield Expected("bids", "physiology" + label, s, ses,
                           _fill(func + "run-{run}_scanphyslog.log", run=runs), any_case=True)
        for ses in SESSIONS + ("pRF", "fLocDur") + tuple(ses for ses, _, _ in second_prf):
            folder, name = f"{sub}/ses-{fmt_ses(ses)}", f"{sub}_ses-{fmt_ses(ses)}"
            yield Expected("bids", "field maps", s, ses, _fill(
                f"{folder}/fmap/{name}_acq-nordic_dir-{{d}}_run-0{{r}}_epi.{{ext}}",
                d=("AP", "PA"), r=range(1, 7), ext=("nii.gz", "json")))
            yield Expected("bids", "original field maps", s, ses, (
                _fill(f"{folder}/fmap/{name}_dir-{{d}}_rec-original_run-0{{r}}_part-{{p}}_epi.nii.gz",
                      d=("AP", "PA"), r=range(1, 7), p=("mag", "phase"))
                + _fill(f"{folder}/fmap/{name}_rec-original_run-0{{r}}_part-{{p}}_phasediff.nii.gz",
                        r=(1, 2, 3), p=("mag", "phase"))))
            directions = ("",) if ses in SBREF_WITHOUT_DIRECTION.get(s, ()) else ("dir-AP_", "dir-PA_")
            yield Expected("bids", "sbref", s, ses, _fill(
                f"{folder}/func/{name}_{{d}}part-{{p}}_sbref.nii.gz", d=directions, p=("mag", "phase")))
            yield Expected("bids", "inplane anatomy", s, ses,
                           (f"{folder}/anat/{name}_acq-GRE_inplaneT2.nii.gz",))
        for ses in SESSIONS:
            memory = f"{sub}/ses-{fmt_ses(ses)}/beh/{sub}_ses-{fmt_ses(ses)}_task-memory_run-01_"
            yield Expected("bids", "memory task", s, ses,
                           (memory + "events.tsv", memory + "output.csv"))
            yield Expected("bids", "memory task eyetracking", s, ses, (memory + "eyetrack.edf",))

        name = f"{sub}/ses-3Tanat/anat/{sub}_ses-3Tanat_"
        yield Expected("bids", "3T anatomy", s, "3Tanat", (
            _fill(name + "run-0{r}_T1w.nii.gz", r=range(1, 7))
            + _fill(name + "run-0{r}_T2w.nii.gz", r=range(1, 4)) + (name + "FLAIR.nii.gz",)))
        name = f"{sub}/ses-AOTanat/anat/{sub}_ses-AOTanat_"
        yield Expected("bids", "7T anatomy", s, "AOTanat", (
            _fill(name + "acq-MEGRE_echo-{e}_part-{p}_T2starw.nii.gz", e=range(1, 5), p=("mag", "phase"))
            + _fill(name + "acq-mp2rageUP_inv-{i}_part-{p}_UNIT1.nii.gz", i=(1, 2), p=("mag", "phase"))
            + (name + "acq-3DTSE_T2w.nii.gz", name + "acq-TOFMRA_angio.nii.gz",
               name + "FLAIR.nii.gz", name + "acq-GRE_inplaneT2.nii.gz")))


def _preproced():
    for s in SUBJECTS:
        sub = f"sub-{fmt_sub(s)}"
        for ses, task, runs in SCANS:
            folder, name = f"{sub}/ses-{fmt_ses(ses)}", f"{sub}_ses-{fmt_ses(ses)}"
            part = "" if task == "AOT" else f"tasks/task-{task}_rec-nordicstc/"
            label = f" {task}" if ses == "fLocDur" else ""
            for res in RESOLUTIONS:
                yield Expected("preproced", f"BOLD{label} {res}", s, ses, _fill(
                    f"{folder}/func/{name}_task-{task}_rec-nordicstc_run-{{run}}_part-mag_bold"
                    f"_space-T1w_res-{res}.{{ext}}", run=runs, ext=("nii.gz", "json")))
            yield Expected("preproced", "inplane anatomy" + label, s, ses,
                           (f"{folder}/anat/{part}{name}_acq-GRE_inplaneT2_corrected.nii.gz",))


def _transforms():
    for s in SUBJECTS:
        sub = f"sub-{fmt_sub(s)}"
        yield Expected("transforms", "MNI", s, None, tuple(f"{sub}/MNI/{sub}_from-{x}" for x in (
            "MNI152NLin6Asym_to-T1w_mode-image_xfm.h5", "T1w_to-MNI152NLin6Asym_mode-image_xfm.h5",
            "T1w_to-MNI152NLin6Asym_xfm.json")))
        yield Expected("transforms", "7T anatomy", s, "AOTanat", tuple(
            f"{sub}/ses-AOTanat/anat/{sub}_ses-AOTanat_{x}_xfm.txt" for x in (
                "acq-3DTSE_from-7T_to-3T", "acq-GRE_from-7T_to-3T", "acq-MEGRE_from-7T_to-3T",
                "acq-TOFMRA_from-7T_to-3T", "acq-mp2rageUP_from-7T_to-3T",
                "from-7T_to-3T_desc-FLAIR")))
        for ses, task, runs in SCANS:
            folder, name = f"{sub}/ses-{fmt_ses(ses)}/", f"{sub}_ses-{fmt_ses(ses)}"
            label = f" {task}" if ses == "fLocDur" else ""
            blocks = 5 if ses == "fLocDur" else 6
            if task != "AOT":
                folder += f"tasks/task-{task}_rec-nordicstc/"
            yield Expected("transforms", "registration" + label, s, ses, (
                (f"{folder}anat/{name}_inplane2fiducial.txt",) + _fill(
                    f"{folder}func/fireants/{name}_task-{task}_rec-nordicstc_run-{{run}}"
                    "_part-mag_bold_desc-rigidaffine_affine.{ext}", run=runs, ext=("mat", "json"))))
            yield Expected("transforms", "distortion" + label, s, ses, counted=(
                (f"{folder}session/grad_nlin", "_warp-itk.nii.gz", 1),) + tuple(
                (f"{folder}fmap/sdc_block_{b}/topup/initial_moving_transform", "_field_disp.nii.gz", 1)
                for b in range(1, blocks + 1)))
            yield Expected("transforms", "motion" + label, s, ses, counted=(
                (f"{folder}func/moco", ".mat", len(runs) * VOLUMES[task]),))


def _glmsingle():
    for s in SUBJECTS:
        sub = f"sub-{fmt_sub(s)}"
        for ses in SESSIONS:
            yield Expected("glmsingle", "design", s, ses, _fill(
                f"per_session/design/design_sub_{s:02d}_ses_{fmt_ses(ses)}_run_{{run}}.npy", run=RUNS))
            name = f"{sub}_ses-{fmt_ses(ses)}_task-AOT_"
            yield Expected("glmsingle", "CIFTI", s, ses, tuple(
                f"cifti/{sub}/ses-{fmt_ses(ses)}/func/{name}{x}" for x in (
                    "space-fsLR_den-170k_desc-betas_bold.dscalar.nii",
                    "space-fsLR_den-170k_desc-betas_bold.json",
                    "space-fsLR_den-170k_desc-betas_manifest.json",
                    "desc-betas_trials.tsv", "desc-betas_trials.json")))
            yield Expected("glmsingle", "fsnative", s, ses, tuple(
                f"surface/fsnative_res-1p25mm_projfrac-avg-0-1-0p1_trilinear_v1/{sub}/"
                f"ses-{fmt_ses(ses)}/{x}"
                for x in ("lh.betas.mgh", "rh.betas.mgh", "trials.tsv", "manifest.json")))
        for ses, res in product(SESSIONS + ("fLocDur",), RESOLUTIONS):
            maps = [(t, d) for t, names in GLMSINGLE_MAPS.items() for d in names.split()]
            if ses != "fLocDur":
                maps += [("D", d) for d in NOISE_CEILINGS]
            folder = f"per_session/{sub}/ses-{fmt_ses(ses)}/space-T1w_res-{res}/"
            yield Expected("glmsingle", f"session maps {res}", s, ses, tuple(
                f"{folder}{sub}_ses-{fmt_ses(ses)}_space-T1w_res-{res}_model-TYPE{t}_desc-{d}.nii.gz"
                for t, d in maps))
        folder = f"per_session/{sub}/ses-fLocDur/per_video"
        yield Expected("glmsingle", "raw per condition 2p0mm", s, "fLocDur",
                       (f"{folder}/condition_map.tsv",), counted=(
                           (f"{folder}/fLoc", "_betas.nii.gz", FLOC_CLIPS),
                           (f"{folder}/Dur", "_betas.nii.gz", len(DURATIONS))))
        for res in RESOLUTIONS:
            folder = f"per_video/{sub}/space-T1w_res-{res}"
            yield Expected("glmsingle", f"per video {res}", s, None, counted=(
                (f"{folder}/fw", "betaszscore.nii.gz", VIDEOS_PER_SUBJECT),
                (f"{folder}/rv", "betaszscore.nii.gz", VIDEOS_PER_SUBJECT)))
            yield Expected("glmsingle", f"per condition {res}", s, "fLocDur",
                           (f"{folder}/condition_map.tsv",), counted=(
                               (f"{folder}/fLoc", "betaszscore.nii.gz", FLOC_CLIPS),
                               (f"{folder}/Dur", "betaszscore.nii.gz", len(DURATIONS))))


def _prf(s, sub, res):
    space = f"space-T1w_res-{res}"
    folder = f"prf/{sub}/space-T1w/res-{res}/"
    name = f"{sub}_ses-pRF_task-pRF_rec-nordicstc_run-"
    fits = _fill(f"{name}{{part}}_model-{{m}}_stage-iter_{space}_desc-prf_params",
                 part=("all", "firsthalf", "secondhalf"), m=tuple(PRF_PARAMETERS))
    volumes = [f"{f}_{p}.nii.gz" for f in fits
               for p in PRF_PARAMETERS[f.split("_model-")[1].split("_")[0]].split()]
    volumes += _fill(f"{name}cv_model-{{m}}_stage-iter_{space}_desc-prf_params_r2.nii.gz",
                     m=tuple(PRF_PARAMETERS))
    yield Expected("localizers", f"prf fits {res}", s, "pRF", (
        tuple(f"{folder}fits/parameter_volumes/{v}" for v in volumes)
        + tuple(f"{folder}fits/parameter_tables/{f}.tsv" for f in fits)
        + tuple(f"{folder}fits/predictions/{f}_predictions.nii.gz" for f in fits)
        + tuple(f"{folder}fits/residuals/{f}_residuals.nii.gz" for f in fits)))
    yield Expected("localizers", f"prf time series {res}", s, "pRF", (
        (f"{folder}noise_ceiling/{name}noiseceiling_part-mag_bold_{space}.nii.gz",)
        + _fill(f"{folder}preprocessing/summaries/{name}{{r}}_part-mag_bold_{space}.nii.gz",
                r=("median", "medianpsc"))
        + _fill(f"{folder}preprocessing/{{step[0]}}/{name}{{r}}_part-mag_bold_{space}"
                "_desc-{step[1]}.nii.gz", r=RUNS, step=(("psc", "psc"), ("filtered", "sgfilter")))))


def _contrast_localizer(s, sub, res, localizer, task, conditions, contrasts):
    name = f"{sub}_ses-fLocDur_task-{task}_space-T1w_res-{res}_"
    folder = f"{localizer}/{sub}/space-T1w/res-{res}/"
    files = (
        (f"{folder}masks/{name}desc-analysed_mask.nii.gz",
         f"{folder}betaseries/{name}betaseries.json", f"{folder}statmaps/{name}statmap.json")
        + _fill(f"{folder}betaseries/{name}desc-{{c}}_betaseries.nii.gz", c=conditions)
        + _fill(f"{folder}statmaps/{name}contrast-{{c}}_stat-{{x}}_statmap.nii.gz",
                c=contrasts, x=("effect", "se", "t")))
    if localizer == "time":
        files += (f"{folder}reliability/{name}desc-durationCurveReliability_map.nii.gz",)
    yield Expected("localizers", f"{localizer} maps {res}", s, "fLocDur", files)


def _localizers():
    yield Expected("localizers", "manifests", files=(
        "prf/manifest.yaml", "floc/manifest.yaml", "time/manifest.yaml",
        "cifti/dataset_description.json"))
    # the stimulus was the same in every run and for everybody
    design = "prf/sub-001/design/sub-001_run-01_"
    yield Expected("localizers", "prf design", files=(
        design + "design_matrix_canonical.npy", design + "timepoints_canonical.csv"))
    for s in SUBJECTS:
        sub = f"sub-{fmt_sub(s)}"
        for res in RESOLUTIONS:
            yield from _prf(s, sub, res)
            yield from _contrast_localizer(s, sub, res, "floc", "fLoc", FLOC_CATEGORIES, FLOC_CONTRASTS)
            yield from _contrast_localizer(s, sub, res, "time", "Dur", DURATIONS, DURATION_CONTRASTS)
        yield Expected("localizers", "trials", s, "fLocDur", _fill(
            "{x[0]}/" + sub + "/design/" + sub + "_ses-fLocDur_task-{x[1]}_trials.{ext}",
            x=(("floc", "fLoc"), ("time", "Dur")), ext=("tsv", "json")))
        name = f"cifti/{sub}/ses-fLocDur/func/{sub}_ses-fLocDur_task-"
        yield Expected("localizers", "fLocDur CIFTI", s, "fLocDur", (
            _fill(name + "{t}_space-fsLR_den-170k_desc-{d}_bold.{ext}", t=("fLoc", "Dur"),
                  d=("betas", "conditionmeans"), ext=("dscalar.nii", "json"))
            + _fill(name + "{t}_desc-betas_trials.{ext}", t=("fLoc", "Dur"), ext=("tsv", "json"))))
        name = f"cifti/{sub}/ses-pRF/func/{sub}_ses-pRF_task-pRF_rec-nordicstc_"
        yield Expected("localizers", "prf CIFTI", s, "pRF", _fill(
            name + "{x}_bold.{ext}", ext=("dtseries.nii", "json"),
            x=[f"run-{r}_space-fsLR_den-170k_desc-psc" for r in RUNS]
            + ["space-fsLR_den-170k_desc-medianpsc"]))


def _anatomy():
    for s in SUBJECTS:
        sub = f"sub-{fmt_sub(s)}"
        images = ("FScortexGM", "FScortexGM_dil", "FScortexGM_sm", "ses-3Tanat_T1w2w",
                  "ses-3Tanat_T1w_FS", "ses-3Tanat_T2w_brain", "ses-3Tanat_T2w_brainmask")
        yield Expected("anatomy", "images", s, None, _fill(
            f"{sub}/fiducial/{sub}_{{i}}.nii.gz", i=images + (
                "ses-3Tanat_T1w_first-rigid", "ses-3Tanat_T2w_first-rigid")))
        for res in RESOLUTIONS:
            yield Expected("anatomy", f"images {res}", s, None, _fill(
                f"{sub}/fiducial/res-{res}/{sub}_{{i}}_T2BM{{x}}.nii.gz",
                i=images, x=("", "_crop", "_crop_resampled")))
        yield Expected("anatomy_7t", "images", s, None, tuple(
            f"{sub}/{folder}/{sub}_ses-AOTanat_{name}.nii.gz" for folder, names in (
                ("T1", ("acq-mp2rageUP_space-3T_T1map", "acq-mp2rageUP_space-3T_T1w",
                        "acq-mp2rageUP_space-3T_desc-borderenhance_T1w",
                        "acq-mp2rageUP_space-3T_desc-mprageise_T1w")),
                ("T2", ("acq-MEGRE_space-3T_T2starmap",)),
                ("qsm", ("acq-MEGRE_space-3T_Chimap", "acq-MEGRE_space-3T_desc-veins_mask",
                         "acq-MEGRE_space-3T_desc-vesselness_Chimap")),
                ("tof", ("acq-TOFMRA_space-3T_desc-arteries_mask",
                         "acq-TOFMRA_space-3T_desc-vesselness_angio")),
                ("artifact_corrected_raw", (
                    _fill("acq-MEGRE_echo-{e}_part-mag_space-3T_T2starw", e=range(1, 5))
                    + _fill("acq-mp2rageUP_inv-{i}_part-mag_space-3T_UNIT1", i=(1, 2))
                    + ("acq-3DTSE_space-3T_T2w", "acq-TOFMRA_space-3T_angio", "space-3T_FLAIR",
                       "acq-GRE_space-3T_inplaneT2")))) for name in names))
        yield Expected("freesurfer", "surfaces", s, None, (
            _fill(sub + "/surf/{h}.{x}", h=HEMIS, x=FREESURFER_SURFACES.split())
            + _fill(sub + "/label/{h}.{x}", h=HEMIS, x=FREESURFER_LABELS.split())))
        yield Expected("freesurfer", "volumes", s, None, _fill(
            sub + "/mri/{x}.mgz", x=FREESURFER_VOLUMES.split()))
        yield Expected("freesurfer", "statistics", s, None, (
            _fill(sub + "/stats/{h}.{x}.stats", h=HEMIS, x=FREESURFER_STATS.split())
            + _fill(sub + "/stats/{x}.stats", x=("aseg", "brainvol", "wmparc"))))
        # the projections to the flatmap were only made for 2p0mm
        yield Expected("pycortex", "subject", s, None, (
            (f"db/{sub}/overlays.svg", f"db/{sub}/cache/flatmask_1024.npz",
             f"db/{sub}/cache/flatverts_1024.npz")
            + _fill(f"db/{sub}/anatomicals/{{x}}.nii.gz", x=("raw", "raw_wm", "aseg"))
            + _fill(f"db/{sub}/cache/flatpixel_res-2p0mm_1024_nearest_{{x}}.npz", x=("d0.8", "l32"))
            + _fill(f"db/{sub}/surfaces/{{x}}_{{h}}.gii", x=("flat", "inflated", "pia", "wm"), h=HEMIS)
            + _fill(f"db/{sub}/transforms/res-{{r}}/{{x}}", r=("0p5mm",) + RESOLUTIONS,
                    x=("matrices.xfm", "reference.nii.gz"))))


def _roi():
    yield Expected("roi", "manifest and tables", files=(
        "MANIFEST.yaml", "README.md", "SHA256SUMS", "dataset_description.json", "index.tsv"))
    yield Expected("roi", "MNI template", files=_fill(
        f"_resources/tpl-CIT168_space-{MNI_TEMPLATE}_res-{MNI_RESOLUTION}_desc-brain_T1w.{{ext}}",
        ext=("nii.gz", "json")))
    yield Expected("roi", "group CIFTI", files=_fill(
        "group/cifti/atlas-{a}/group_space-fsLR{d}_atlas-{a}_dlabel.{ext}",
        a=PUBLISHED_ATLASES, d=("170k", "32k"), ext=("nii", "json")))
    yield Expected("roi", "group fsaverage", files=_fill(
        "group/fsaverage/atlas-{a}/group_space-fsaverage_atlas-{a}_hemi-{h}_mpm.{ext}",
        a=PUBLISHED_ATLASES, h="LR", ext=("annot", "json")), counted=tuple(
            (f"group/fsaverage/atlas-{a}", ("_desc-prob.func.gii", "_desc-prob.json"),
             2 * sum(SURFACE_ATLASES[a][:2])) for a in PUBLISHED_ATLASES))
    group = f"group/mni_volume/atlas-{{a}}/res-{MNI_RESOLUTION}/cons-{{c}}"
    # the map of both hemispheres together exists for the names that both have
    maps = {(a, c): left + right + (left + right - names)
            for a, (left, right, names) in SURFACE_ATLASES.items() for c in ROI_CONSTRAINTS}
    maps["fs_aseg", "labels"] = ASEG_ROIS
    yield Expected("roi", "group MNI volume", counted=tuple(
        (group.format(a=a, c=c), (f"_{x}.nii.gz", f"_{x}.json"), 2 * n)
        for (a, c), n in maps.items() for x in ("desc-prob_probseg", "desc-majority_mask")))
    yield Expected("roi", "group quality control", files=(
        "group/qc/validation_report.json",
        *_fill("group/qc/source_atlases/atlas-{a}_on-fsaverage.png", a=PUBLISHED_ATLASES)))
    for s in SUBJECTS:
        sub = f"sub-{fmt_sub(s)}"
        yield Expected("roi", "CIFTI", s, None, _fill(
            sub + "/cifti/atlas-{a}/" + sub + "_space-fsLR_den-170k_atlas-{a}_dlabel.{ext}",
            a=SURFACE_ATLASES, ext=("nii", "json")))
        yield Expected("roi", "fsnative", s, None, _fill(
            sub + "/fsnative/atlas-{a}/annot/" + sub + "_atlas-{a}_hemi-{h}.{ext}",
            a=SURFACE_ATLASES, h="LR", ext=("annot", "json")), counted=tuple(
                (f"{sub}/fsnative/atlas-{a}/labels", (".label.gii", ".json"), 2 * (left + right))
                for a, (left, right, _) in SURFACE_ATLASES.items()))
        # masks of one hemisphere and of both; FreeSurfer's aseg has only the latter
        masks = {(a, c): sum(n) for a, n in SURFACE_ATLASES.items() for c in ROI_CONSTRAINTS}
        masks["fs_aseg", "labels"] = ASEG_ROIS - (s in WITHOUT_HYPOINTENSITIES)
        for kind, folder, space, res in (
            ("volume 2p0mm", "fsnative_volume", "", "2p0mm"),
            ("volume 1p25mm", "fsnative_volume", "", "1p25mm"),
            (f"MNI volume {MNI_RESOLUTION}", "mni_volume", f"_space-{MNI_TEMPLATE}", MNI_RESOLUTION),
        ):
            where = f"{sub}/{folder}/atlas-{{a}}/res-{res}/cons-{{c}}"
            yield Expected("roi", kind, s, None, tuple(
                f"{where}/{sub}{space}_atlas-{{a}}{h}_res-{res}_cons-{{c}}_dseg.{ext}".format(a=a, c=c)
                for a, c in masks for h in (("",) if a == "fs_aseg" else ("", "_hemi-L", "_hemi-R"))
                for ext in ("nii.gz", "tsv", "json")), counted=tuple(
                    (where.format(a=a, c=c), ("_mask.nii.gz", "_mask.json"), 2 * n)
                    for (a, c), n in masks.items()))
        yield Expected("roi", "quality control", s, None, (
            _fill(f"{sub}/qc/atlas-{{a}}_on-{sub}.png", a=PUBLISHED_ATLASES)
            + _fill(sub + "/qc/atlas-{a}_volflat_res-{r}_cons-{c}.png", a=PUBLISHED_ATLASES,
                    r=RESOLUTIONS, c=("balanced", "pyc_line_nearest"))
            + _fill(sub + "/qc/atlas-{a}_volumetric_res-{r}_cons-{c}.png", a=PUBLISHED_ATLASES,
                    r=RESOLUTIONS, c=ROI_CONSTRAINTS)))


def _eyetracking():
    yield Expected("eyetracking", "tables", files=("manifest.yaml", "trials.tsv", "qc_runs.tsv"))
    for s, ses in product(SUBJECTS, SESSIONS):
        name = f"sub-{fmt_sub(s)}_ses-{fmt_ses(ses)}"
        yield Expected("eyetracking", "runs", s, ses, _fill(
            f"sub-{fmt_sub(s)}/ses-{fmt_ses(ses)}/{name}_task-AOT_run-{{run}}_desc-{{x}}", run=RUNS,
            x=("samples_eyetrack.h5", "events_eyetrack.tsv", "trials_eyetrack.tsv", "qc_eyetrack.json")))


def _physio():
    yield Expected("physio", "tables", files=(
        "trials.tsv", "trials.json", "qc_runs.tsv", "qc_runs.json",
        "desc-beats_physio.json", "desc-breaths_physio.json"))
    sessions = [("runs", ses, (("AOT", RUNS),)) for ses in SESSIONS] + [
        ("localizer runs", "pRF", (("pRF", RUNS),)),
        ("localizer runs", "fLocDur", (("fLoc", LOCALIZER_RUNS), ("Dur", LOCALIZER_RUNS)))]
    for s, (kind, ses, tasks) in product(SUBJECTS, sessions):
        name = f"sub-{fmt_sub(s)}_ses-{fmt_ses(ses)}"
        yield Expected("physio", kind, s, ses, tuple(f for task, runs in tasks for f in _fill(
            f"sub-{fmt_sub(s)}/ses-{fmt_ses(ses)}/{name}_task-{task}_run-{{run}}_{{x}}", run=runs,
            x=("recording-pulsebelt_physio.tsv.gz", "recording-pulsebelt_physio.json",
               "desc-beats_physio.tsv", "desc-breaths_physio.tsv"))))


def _stimuli():
    clips = _fill("{v}_{d}", v=VIDEOS, d=("fw", "rv"))
    forward = _fill("{v}_fw", v=VIDEOS)
    yield Expected("videos", "clips", files=tuple(f"{c}.mp4" for c in clips))
    yield Expected("pictures", "stills", files=tuple(f"{c}.png" for c in clips))
    for kind, which, name in (
        ("online behaviour", clips, "behavior/online_behavior.yaml"),
        ("behaviour (signal detection)", clips, "behavior_sdt/behavior_sdt.yaml"),
        ("behaviour (confidence)", clips, "behavior_sdt_confidence/behavior_sdt_confidence.yaml"),
        ("motion energy 16 Hz", clips, "motion_energy/source_16hz/{c}.h5"),
        ("motion energy 32 Hz", forward, "motion_energy/source_32hz/{c}.npy"),
        ("motion energy display", forward, "motion_energy/display/{c}.h5"),
        ("descriptions", forward, "qwen_description/{c}.txt"),
        ("description embeddings", forward, "qwen_embedding/{c}_embedding.json"),
        ("sentence embeddings", forward, "sbert_embeddings/{c}.npy"),
        ("captions", clips, "captioning/GIT/{c}.mp4_GIT.csv"),
        ("action classification", clips, "action_classification/X3D/{c}.mp4_X3D.csv"),
        ("depth", clips, "depth_estimation/MiDaS/{c}.mp4_MiDaS.hdf5"),
        ("semantic segmentation", clips, "semantic_segmentation/FCN_ResNet101/{c}_FCN_ResNet101.hdf5"),
        ("instance segmentation", clips,
         "instance_segmentation/MaskRCNN_ResNet50_FPN/{c}_MaskRCNN_ResNet50_FPN.hdf5"),
        ("object detection", clips,
         "object_detection/fasterrcnn_resnet50_fpn_v2/{c}_fasterrcnn_resnet50_fpn_v2.hdf5"),
    ):
        yield Expected("video_annotations", kind,
                       files=tuple(f"{c}.mp4/" + name.format(c=c) for c in which))
    # a text file says so if nothing was detected in a clip
    for kind, folder in (("keypoints", "keypoints/KeypointRCNN_ResNet50"),
                         ("action detection", "action_detection/slowfast_r50_detection")):
        yield Expected("video_annotations", kind, counted=tuple(
            (f"{c}.mp4/{folder}", (".hdf5", ".txt"), 1) for c in clips))
    yield Expected("video_annotations", "tables", files=(
        "manifest/online_behavior.tsv", "manifest/behavior_sdt.tsv", "manifest/behavior_sdt.yml",
        "manifest/behavior_sdt_confidence.tsv", "manifest/behavior_sdt_confidence.yml"))


def expected():
    """All :class:`Expected` rows. Does not look at the disk."""
    rows = []
    for part in (_bids, _preproced, _transforms, _glmsingle, _localizers, _anatomy, _roi,
                 _eyetracking, _physio, _stimuli):
        rows.extend(part())
    return rows


# --------------------------------------------------------------------------
# the comparison with the disk
# --------------------------------------------------------------------------

#: Columns of the table that :func:`coverage` returns.
COLUMNS = ["store", "kind", "subject", "session", "n_expected", "n_found", "status", "missing",
           "reason"]


def _file_sizes(folder):
    """``{name: bytes}`` of the files in a folder; empty if there is no folder."""
    sizes = {}
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if not entry.is_dir():
                        sizes[entry.name] = entry.stat().st_size
                except FileNotFoundError:      # a link to nothing
                    pass
    except (FileNotFoundError, NotADirectoryError):
        pass
    return sizes


def _known_gap(row, name):
    """The reason why a file of this row may be missing, or ``None``."""
    for gap in KNOWN_GAPS:
        if (gap.store, gap.subject, gap.session) == (row.store, row.subject, row.session) and (
                fnmatchcase(row.kind, gap.kind) and fnmatchcase(name, gap.files)):
            return gap.reason
    return None


def _compare(row, listing):
    """One row of the table. ``listing(folder)`` gives ``{name: bytes}``."""
    missing, reasons, found = [], set(), 0
    for path in row.files:
        folder, name = os.path.split(path)
        sizes = listing(folder)
        if row.any_case:
            sizes = {n.lower(): size for n, size in sizes.items()}
        if sizes.get(name.lower() if row.any_case else name):
            found += 1
        else:
            missing.append(path + (" (empty)" if name in sizes else ""))
            reasons.add(_known_gap(row, name))
    for folder, ending, n in row.counted:
        n_here = sum(1 for name, size in listing(folder).items() if name.endswith(ending) and size)
        found += min(n_here, n)
        if n_here != n:
            pattern = "*" + (ending if isinstance(ending, str) else " or *".join(ending))
            missing.append(f"{folder}/{pattern} ({n_here} files instead of {n})")
            reasons.add(_known_gap(row, pattern))
    status = "ok" if not missing else "gap" if None in reasons else "known gap"
    return {
        "store": row.store, "kind": row.kind, "subject": row.subject, "session": row.session,
        "n_expected": len(row.files) + sum(n for _, _, n in row.counted), "n_found": found,
        "status": status, "missing": missing,
        "reason": "; ".join(sorted(r for r in reasons if r)),
    }


def coverage(root_dir=None, config=None, stores=None, subjects=None, workers=16):
    """Compare the dataset with what is expected.

    Parameters:
        root_dir: Dataset root (alternative to ``config``).
        config: :class:`~AOTaccess.config.Config`; the packaged one by default.
        stores: Names of the stores to look at (default: all).
        subjects: Subject numbers to look at (default: all). Files that belong to
            no subject are left out if this is given.
        workers: Number of folders listed at the same time.

    Returns:
        pandas.DataFrame: one row per store, kind of file, subject and session:
        ``n_expected`` and ``n_found`` files, ``status`` (``"ok"``, ``"known
        gap"`` or ``"gap"``), the list ``missing`` and the ``reason`` of a known
        gap. An empty file counts as missing.
    """
    config = config or Config(root_dir=root_dir)
    rows = [
        row for row in expected()
        if (stores is None or row.store in stores)
        and (subjects is None or row.subject in subjects)
    ]
    roots = {store: str(config.path(store)) for store in {row.store for row in rows}}
    folders = sorted({
        os.path.join(roots[row.store], folder)
        for row in rows
        for folder in [os.path.dirname(f) for f in row.files] + [c[0] for c in row.counted]
    })
    with ThreadPoolExecutor(workers) as pool:
        sizes = dict(zip(folders, pool.map(_file_sizes, folders)))
    table = pd.DataFrame([
        _compare(row, lambda folder, root=roots[row.store]: sizes[os.path.join(root, folder)])
        for row in rows
    ], columns=COLUMNS)
    # keep whole numbers next to labels and empty values
    table["subject"] = pd.array([row.subject for row in rows], dtype="Int64")
    table["session"] = pd.Series([row.session for row in rows], dtype=object)
    return table


def unknown_entries(root_dir=None, config=None, stores=None):
    """Paths at the top of the stores that :data:`KNOWN_ENTRIES` does not describe."""
    config = config or Config(root_dir=root_dir)
    unknown = []
    for (store, template), names in KNOWN_ENTRIES.items():
        if stores is not None and store not in stores:
            continue
        patterns = names.split()
        subjects = [fmt_sub(s) for s in SUBJECTS] if "{sub}" in template else [None]
        for folder in (template.format(sub=s) for s in subjects):
            path = config.path(store) / folder
            if path.is_dir():
                unknown += [
                    str(path / name) for name in sorted(os.listdir(path))
                    if not name.startswith(".") and not any(fnmatchcase(name, p) for p in patterns)
                ]
    return unknown


def format_gaps(table, shown=5):
    """The gaps that are not known, as text: at most ``shown`` files for each."""
    lines = []
    for _, row in table[table.status == "gap"].iterrows():
        who = "" if pd.isna(row.subject) else f" sub-{fmt_sub(int(row.subject))}"
        when = "" if row.session is None else f" ses-{fmt_ses(row.session)}"
        lines.append(f"{row.store}, {row.kind}{who}{when}: "
                     f"{row.n_found} of {row.n_expected} files. Missing:")
        lines += [f"    {path}" for path in row.missing[:shown]]
        if len(row.missing) > shown:
            lines.append(f"    ... and {len(row.missing) - shown} more")
    return "\n".join(lines)


def format_unknown(paths):
    """The unknown entries as text, with what to do about them."""
    if not paths:
        return ""
    return "\n".join([f"    {path}" for path in paths] + [
        "If they belong here, add them to KNOWN_ENTRIES in AOTaccess/coverage.py, say what files "
        "to expect, and give them a rule in AOTaccess/release/rules.yml."])


def main(argv=None):
    """The command line; returns 1 if there are new gaps or unknown entries."""
    parser = argparse.ArgumentParser(
        prog="python -m AOTaccess.coverage",
        description="Compare the dataset with what it should hold.")
    parser.add_argument("--root", help="dataset root (default: the paths in settings.yml)")
    parser.add_argument("--store", action="append", help="only this store; may be repeated")
    parser.add_argument("--sub", action="append", type=int, choices=SUBJECTS,
                        help="only this subject; may be repeated")
    parser.add_argument("--csv", metavar="FILE", help="write the full table here")
    args = parser.parse_args(argv)
    try:
        config = Config(root_dir=args.root)
        for store in args.store or []:
            config.path(store)
        table = coverage(config=config, stores=args.store, subjects=args.sub)
        unknown = unknown_entries(config=config, stores=args.store)
    except AOTAccessError as exc:
        print(f"coverage: {exc}", file=sys.stderr)
        return 2
    if args.csv:
        table.assign(missing=table.missing.str.join(" ")).to_csv(args.csv, index=False)

    if len(table):
        summary = table.groupby(["store", "kind"], sort=False).agg(
            expected=("n_expected", "sum"), found=("n_found", "sum"),
            gaps=("status", lambda s: (s == "gap").sum()),
            known_gaps=("status", lambda s: (s == "known gap").sum()))
        print(summary.to_string())
        print("\n" + NOT_CHECKED)
    known = table[table.status == "known gap"]
    if len(known):
        print("\nKnown gaps")
        print(known[["store", "kind", "subject", "session", "n_expected", "n_found", "reason"]]
              .to_string(index=False, na_rep="-"))
    gaps = format_gaps(table)
    print("\nNew gaps\n" + gaps if gaps else "\nNo new gaps.")
    print("\nUnknown entries\n" + format_unknown(unknown) if unknown else "No unknown entries.")
    return 1 if gaps or unknown else 0


if __name__ == "__main__":
    sys.exit(main())

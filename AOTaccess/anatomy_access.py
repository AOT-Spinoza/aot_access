"""Access to per-subject anatomical reference images."""

import nibabel as nib
import numpy as np

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.grayordinates import normalize_hemi
from AOTaccess.naming import fmt_sub


# FreeSurfer cortex gray-matter mask variants (suffix after `sub-XXX_`).
# All three live under `anat-3T/<sub>/fiducial/res-XpXmm/` and share the
# affine of the corresponding `space-T1w_res-XpXmm` EPI grid.
_GM_VARIANTS = {
    "cortex":     "FScortexGM_T2BM_crop_resampled",      # binary, ~60 k voxels (sub-001 / 2p0mm)
    "cortex_dil": "FScortexGM_dil_T2BM_crop_resampled",  # dilated binary, ~100 k
    "cortex_sm":  "FScortexGM_sm_T2BM_crop_resampled",   # smoothed float in [0, 1], ~160 k nonzero
}

# 7T anatomy: name -> (folder, file suffix after `sub-XXX_ses-AOTanat_`, unit, description).
_ANAT_7T = {
    "T1map": ("T1", "acq-mp2rageUP_space-3T_T1map", "ms",
              "quantitative T1 from MP2RAGE"),
    "T2starmap": ("T2", "acq-MEGRE_space-3T_T2starmap", "ms",
                  "quantitative T2* from the multi-echo GRE (stored values stop at 300)"),
    "Chimap": ("qsm", "acq-MEGRE_space-3T_Chimap", "ppm",
               "magnetic susceptibility (QSM) from the multi-echo GRE"),
    "veins": ("qsm", "acq-MEGRE_space-3T_desc-veins_mask", "binary",
              "vein mask, from the susceptibility map (a fraction where resampled)"),
    "arteries": ("tof", "acq-TOFMRA_space-3T_desc-arteries_mask", "binary",
                 "artery mask, from the time-of-flight angiogram (a fraction where resampled)"),
    "Chimap_vesselness": ("qsm", "acq-MEGRE_space-3T_desc-vesselness_Chimap", "a.u.",
                          "vesselness of the susceptibility map"),
    "angio_vesselness": ("tof", "acq-TOFMRA_space-3T_desc-vesselness_angio", "a.u.",
                         "vesselness of the time-of-flight angiogram"),
    "T1w": ("T1", "acq-mp2rageUP_space-3T_T1w", "a.u.",
            "T1-weighted MP2RAGE image"),
    "T1w_mprageise": ("T1", "acq-mp2rageUP_space-3T_desc-mprageise_T1w", "a.u.",
                      "T1-weighted MP2RAGE image, MPRAGEised"),
    "T1w_borderenhance": ("T1", "acq-mp2rageUP_space-3T_desc-borderenhance_T1w", "a.u.",
                          "T1-weighted MP2RAGE image, border-enhanced"),
    "UNIT1_inv-1": ("artifact_corrected_raw", "acq-mp2rageUP_inv-1_part-mag_space-3T_UNIT1",
                    "a.u.", "MP2RAGE magnitude, first inversion"),
    "UNIT1_inv-2": ("artifact_corrected_raw", "acq-mp2rageUP_inv-2_part-mag_space-3T_UNIT1",
                    "a.u.", "MP2RAGE magnitude, second inversion"),
    "T2starw_echo-1": ("artifact_corrected_raw", "acq-MEGRE_echo-1_part-mag_space-3T_T2starw",
                       "a.u.", "multi-echo GRE magnitude, TE 3.0 ms"),
    "T2starw_echo-2": ("artifact_corrected_raw", "acq-MEGRE_echo-2_part-mag_space-3T_T2starw",
                       "a.u.", "multi-echo GRE magnitude, TE 11.5 ms"),
    "T2starw_echo-3": ("artifact_corrected_raw", "acq-MEGRE_echo-3_part-mag_space-3T_T2starw",
                       "a.u.", "multi-echo GRE magnitude, TE 20.0 ms"),
    "T2starw_echo-4": ("artifact_corrected_raw", "acq-MEGRE_echo-4_part-mag_space-3T_T2starw",
                       "a.u.", "multi-echo GRE magnitude, TE 28.5 ms"),
    "T2w": ("artifact_corrected_raw", "acq-3DTSE_space-3T_T2w", "a.u.",
            "T2-weighted 3D TSE"),
    "FLAIR": ("artifact_corrected_raw", "space-3T_FLAIR", "a.u.", "FLAIR"),
    "angio": ("artifact_corrected_raw", "acq-TOFMRA_space-3T_angio", "a.u.",
              "time-of-flight angiogram"),
    "inplaneT2": ("artifact_corrected_raw", "acq-GRE_space-3T_inplaneT2", "a.u.",
                  "in-plane T2 GRE; not available for sub-001 and sub-005"),
}

# The originals, and the grids of the betas on which there are copies of them.
_ANAT_7T_RESOLUTIONS = ("0p5mm", "2p0mm", "1p25mm")
# Depths of the copies on the surface: the centres of 10 layers of equal volume.
_ANAT_7T_DEPTHS = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)


def _resampled_7t_parts(suffix):
    """What the names of the resampled files are made of, from the suffix of the original.

    ``"acq-MEGRE_space-3T_desc-veins_mask"`` gives ``("acq-MEGRE_", "veinsFraction",
    "probseg")``. A mask becomes a fraction when it is resampled.
    """
    before, after = suffix.split("space-3T_")
    desc, _, kind = after.rpartition("_")
    desc = desc.replace("desc-", "")
    return (before, desc + "Fraction", "probseg") if kind == "mask" else (before, desc, kind)


class AnatomyAccess:
    def __init__(self, root_dir=None, config=None):
        """Initialize an AnatomyAccess instance.

        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)

    # ------------------------------------------------------------------
    # FreeSurfer cortex gray-matter mask (T1w, multi-resolution)
    # ------------------------------------------------------------------
    def gray_matter_mask_path(self, sub, resolution="2p0mm", variant="cortex"):
        """Path to a FreeSurfer cortex gray-matter mask on the EPI grid.

        ``variant`` selects the version produced by the anatomy pipeline:

        - ``"cortex"`` — canonical FreeSurfer cortex GM mask, binary;
        - ``"cortex_dil"`` — dilated (broader), binary;
        - ``"cortex_sm"`` — smoothed soft mask, float in [0, 1].

        The mask shares its affine with ``space-T1w_res-{resolution}``
        derivatives (GLMsingle, preprocessed BOLD), so it drops in as a
        voxel selector with no resampling.
        """
        if variant not in _GM_VARIANTS:
            raise ValueError(
                f"Unknown gray-matter mask variant {variant!r}; "
                f"available: {sorted(_GM_VARIANTS)}"
            )
        sub_t = fmt_sub(sub)
        return (
            self.config.anatomy_root()
            / f"sub-{sub_t}"
            / "fiducial"
            / f"res-{resolution}"
            / f"sub-{sub_t}_{_GM_VARIANTS[variant]}.nii.gz"
        )

    def read_gray_matter_mask(self, sub, resolution="2p0mm", variant="cortex"):
        """Read a FreeSurfer cortex gray-matter mask.

        Return type follows the variant:

        - ``"cortex"`` / ``"cortex_dil"`` → 3-D boolean array (the masks
          are binary on disk).
        - ``"cortex_sm"`` → 3-D float array in ``[0, 1]`` (soft mask;
          threshold yourself if you want a boolean — e.g.
          ``read_gray_matter_mask(..., variant="cortex_sm") > 0.5``).

        Parameters:
            sub (int): Subject number.
            resolution (str): EPI grid, e.g. ``"2p0mm"`` or ``"1p25mm"``.
            variant (str): ``"cortex"`` | ``"cortex_dil"`` | ``"cortex_sm"``.
        """
        path = self.gray_matter_mask_path(sub, resolution=resolution, variant=variant)
        if not path.exists():
            raise DataNotFoundError(
                f"Gray-matter mask not found: {path} "
                f"(sub={sub}, resolution={resolution}, variant={variant})"
            )
        arr = nib.load(path).get_fdata()
        if variant in {"cortex", "cortex_dil"}:
            return arr > 0          # binary on disk → bool
        return arr                   # soft mask → float

    # ------------------------------------------------------------------
    # full T1w volume
    # ------------------------------------------------------------------
    def t1w_path(self, sub, resolution="2p0mm"):
        """Path to the cropped T1w anatomy on an AOT EPI grid.

        The returned image shares its shape and affine with the corresponding
        ``space-T1w_res-{resolution}`` functional derivatives.  This makes it
        suitable as an anatomical underlay for GLMsingle maps without an
        additional resampling step.
        """
        sub_t = fmt_sub(sub)
        return (
            self.config.anatomy_root()
            / f"sub-{sub_t}"
            / "fiducial"
            / f"res-{resolution}"
            / f"sub-{sub_t}_ses-3Tanat_T1w_FS_T2BM_crop_resampled.nii.gz"
        )

    def read_t1w(self, sub, resolution="2p0mm"):
        """Read the cropped T1w anatomy on the requested EPI grid."""
        path = self.t1w_path(sub, resolution=resolution)
        if not path.exists():
            raise DataNotFoundError(
                f"Anatomy T1w not found: {path} "
                f"(sub={sub}, resolution={resolution})"
            )
        return nib.load(path)

    # ------------------------------------------------------------------
    # fiducial T2w target + brain mask (registration display videos)
    # ------------------------------------------------------------------
    def t2w_fiducial_path(self, sub, resolution="2p0mm"):
        """Path to the cropped T2w fiducial target on the EPI grid.

        This is the anatomy the registration display videos outline in cyan;
        it shares shape/affine with ``space-T1w_res-{resolution}`` derivatives.
        """
        sub_t = fmt_sub(sub)
        return (
            self.config.anatomy_root()
            / f"sub-{sub_t}"
            / "fiducial"
            / f"res-{resolution}"
            / f"sub-{sub_t}_ses-3Tanat_T2w_brain_T2BM_crop_resampled.nii.gz"
        )

    def fiducial_mask_path(self, sub, resolution="2p0mm"):
        """Path to the brain mask that accompanies the fiducial T2w target."""
        sub_t = fmt_sub(sub)
        return (
            self.config.anatomy_root()
            / f"sub-{sub_t}"
            / "fiducial"
            / f"res-{resolution}"
            / f"sub-{sub_t}_ses-3Tanat_T2w_brainmask_T2BM_crop_resampled.nii.gz"
        )

    def read_t2w_fiducial(self, sub, resolution="2p0mm"):
        """Read the cropped T2w fiducial target."""
        path = self.t2w_fiducial_path(sub, resolution=resolution)
        if not path.exists():
            raise DataNotFoundError(
                f"Anatomy fiducial T2w not found: {path} "
                f"(sub={sub}, resolution={resolution})"
            )
        return nib.load(path)

    def read_fiducial_mask(self, sub, resolution="2p0mm"):
        """Read the fiducial brain mask."""
        path = self.fiducial_mask_path(sub, resolution=resolution)
        if not path.exists():
            raise DataNotFoundError(
                f"Anatomy fiducial brain mask not found: {path} "
                f"(sub={sub}, resolution={resolution})"
            )
        return nib.load(path)

    # ------------------------------------------------------------------
    # 7T quantitative anatomy (0.5 mm, beta grids, surface)
    # ------------------------------------------------------------------
    @staticmethod
    def anat7t_maps():
        """The 7T images by name: ``{name: {"unit": ..., "description": ...}}``.

        ``"T1map"`` (ms), ``"T2starmap"`` (ms) and ``"Chimap"`` (ppm) are
        quantitative and comparable across subjects. ``"veins"`` and
        ``"arteries"`` are binary masks at 0.5 mm; on the grids of the betas
        and on the surface they are **fractions** from 0 to 1. The rest are
        contrast images in arbitrary units.
        """
        return {
            name: {"unit": unit, "description": description}
            for name, (_, _, unit, description) in _ANAT_7T.items()
        }

    @staticmethod
    def anat7t_depths():
        """The 10 cortical depths of :meth:`read_anat7t_surface`, one per row.

        Fractions of the local cortical volume, counted from the white surface
        (0) to the pial surface (1): 0.05, 0.15, ... 0.95.
        """
        return np.array(_ANAT_7T_DEPTHS)

    def _anat7t_dir(self, sub):
        return self.config.path("anatomy_7t") / f"sub-{fmt_sub(sub)}"

    @staticmethod
    def _anat7t_entry(name):
        """Folder and file suffix of the 0.5 mm image."""
        if name not in _ANAT_7T:
            raise ValueError(f"Unknown 7T image {name!r}; available: {list(_ANAT_7T)}")
        return _ANAT_7T[name][:2]

    def anat7t_path(self, sub, name, resolution="0p5mm"):
        """Path to one 7T image; ``name`` is a key of :meth:`anat7t_maps`.

        ``resolution`` is ``"0p5mm"`` (the original), ``"2p0mm"`` or ``"1p25mm"``.
        """
        folder, suffix = self._anat7t_entry(name)
        if resolution not in _ANAT_7T_RESOLUTIONS:
            raise ValueError(
                f"resolution of a 7T image must be one of {_ANAT_7T_RESOLUTIONS}, got {resolution!r}")
        if resolution != "0p5mm":
            folder = f"res-{resolution}"
            before, desc, kind = _resampled_7t_parts(suffix)
            desc = f"desc-{desc}_" if desc else ""
            suffix = f"{before}space-3T_res-{resolution}_{desc}{kind}"
        return self._anat7t_dir(sub) / folder / f"sub-{fmt_sub(sub)}_ses-AOTanat_{suffix}.nii.gz"

    def anat7t_surface_path(self, sub, name, hemi):
        """Path to one 7T image on the surface of one hemisphere (``"L"`` or ``"R"``)."""
        before, desc, kind = _resampled_7t_parts(self._anat7t_entry(name)[1])
        desc = desc[:1].upper() + desc[1:]
        return self._anat7t_dir(sub) / "fsnative" / (
            f"sub-{fmt_sub(sub)}_ses-AOTanat_{before}hemi-{normalize_hemi(hemi)}"
            f"_space-fsnative_desc-equivol10{desc}_{kind}.func.gii")

    def available_anat7t(self, sub):
        """Names of the 7T images that exist for one subject (at 0.5 mm)."""
        root = self._anat7t_dir(sub)
        if not root.is_dir():
            raise DataNotFoundError(f"No 7T anatomy for this subject: {root}")
        return [name for name in _ANAT_7T if self.anat7t_path(sub, name).exists()]

    def read_anat7t(self, sub, name, resolution="0p5mm"):
        """Read one 7T image as stored: the 0.5 mm original, or its copy on a beta grid.

        Parameters:
            sub (int): Subject number.
            name (str): A key of :meth:`anat7t_maps`.
            resolution (str): ``"0p5mm"`` (default) for the original.
                ``"2p0mm"`` or ``"1p25mm"`` for the grid of the ``space-T1w``
                betas of that resolution, where each value is the mean of the
                original over the voxel.

        **Missing data is 0 in the 0.5 mm originals and NaN on the beta
        grids.** The susceptibility map and the vein maps cover slightly less
        than the others: 1 to 2 % of the voxels of the default brain mask have
        no data. World coordinates agree with the ``space-T1w`` functional data
        at every resolution.

        **At 0.5 mm.** All of a subject's 7T images share one grid,
        ``(512, 512, 512)``, which is also the grid of the subject's
        FreeSurfer reconstruction (``mri/T1.mgz``, ``ribbon.mgz``), so those
        index each other directly.

        **On a beta grid.** Shape and affine are those of the betas, so a
        brain mask of the same resolution selects the same voxels in both.
        ``"veins"`` and ``"arteries"`` are not masks here: they hold the
        fraction of the voxel (of its part with data) that is vessel, 0 to 1.

        Returns a ``nibabel`` image, which loads its data only when asked. For
        the originals use ``np.asarray(img.dataobj, dtype=np.float32)`` rather
        than ``img.get_fdata()`` to need 0.5 GB per image instead of 1 GB.
        """
        path = self.anat7t_path(sub, name, resolution)
        if not path.exists():
            raise DataNotFoundError(
                f"7T image not found: {path} (sub={sub}, name={name}, resolution={resolution})")
        return nib.load(path)

    def read_anat7t_surface(self, sub, name, hemi=None):
        """Read one 7T image on the subject's cortical surface: float32 ``(10, vertices)``.

        Row *i* is the depth ``anat7t_depths()[i]``: the first row lies just
        above the white matter, the last just below the pial surface.
        Columns are the vertices of the subject's FreeSurfer surfaces, those
        of ``AOTSubject.get_betas(space="fsnative")`` in the same order.

        Parameters:
            sub (int): Subject number.
            name (str): A key of :meth:`anat7t_maps`.
            hemi (str): ``"L"`` or ``"R"``; default both, left then right.

        **NaN is missing data** (the 0.5 mm originals use 0), and the medial
        wall is NaN. ``"veins"`` and ``"arteries"`` are fractions from 0 to 1,
        not masks. Neighbouring depths are not independent: the cortex is only
        about 5 voxels of 0.5 mm thick.
        """
        depths = []
        for h in ("L", "R") if hemi is None else (hemi,):
            path = self.anat7t_surface_path(sub, name, h)
            if not path.exists():
                raise DataNotFoundError(
                    f"7T surface map not found: {path} (sub={sub}, name={name}, hemi={h})")
            depths.append(np.stack([array.data for array in nib.load(path).darrays]))
        return np.concatenate(depths, axis=1)

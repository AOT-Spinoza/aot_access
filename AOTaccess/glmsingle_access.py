import nibabel as nib
from pathlib import Path

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.naming import fmt_sub, fmt_ses, fmt_video


MODEL_ENTITY_MAP = {
    "TYPEA_ONOFF": "TYPEA",
    "TYPEB_FITHRF": "TYPEB",
    "TYPEC_FITHRF_GLMDENOISE": "TYPEC",
    "TYPED_FITHRF_GLMDENOISE_RR": "TYPED",
}

def build_per_session_bids_nii(sub, ses, resolution, model, desc):
    model_entity = MODEL_ENTITY_MAP.get(model, model)
    return f"sub-{fmt_sub(sub)}_ses-{fmt_ses(ses)}_space-T1w_res-{resolution}_model-{model_entity}_desc-{desc}.nii.gz"


def build_per_video_bids_nii(sub, resolution, model, video_num, zscore=True):
    model_entity = MODEL_ENTITY_MAP.get(model, model)
    suffix = "betaszscore" if zscore else "betas"
    return f"sub-{fmt_sub(sub)}_space-T1w_res-{resolution}_model-{model_entity}_desc-{fmt_video(video_num)}{suffix}.nii.gz"


def build_figure_bids_png(sub, ses, resolution, desc):
    return f"sub-{fmt_sub(sub)}_ses-{fmt_ses(ses)}_space-T1w_res-{resolution}_desc-{desc}.png"


class GLMSingleAccess:
    def __init__(self, stctype="nordicstc", root_dir=None, config=None):
        """Initialize a GLMSingleAccess instance.

        Parameters:
            stctype (str): Slice-timing-correction type, default "nordicstc".
            root_dir: A dataset root (paths resolved relative to it), or - for
                backwards compatibility with older call sites - the GLMSingle
                directory itself (recognised when it already contains
                ``per_session``).
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        glmsingle_dir = self.config.path("glmsingle")
        if root_dir is not None and not (glmsingle_dir / "per_session").is_dir():
            # Older call sites pass the GLMSingle directory as ``root_dir``,
            # which the layout lookup would then nest twice
            # (<glmsingle>/derivatives/glmsingle). Accept it directly instead.
            candidate = Path(root_dir)
            if (candidate / "per_session").is_dir():
                glmsingle_dir = candidate
        self.glmsingle_main_dir = glmsingle_dir / "per_session"
        self.video_betas_dir = glmsingle_dir / "per_video"
        self.stctype = stctype

    def get_glm_dir_path(self):
        """
        Get the path to the main glmsingle directory.

        Parameters:
            None

        Returns:
            pathlib.Path: The path to glmsingle_main_dir.
        """
        return self.glmsingle_main_dir

    def get_nii_dir_path(
        self,
        sub: int,
        ses: int,
        glmtype: str = None,
        resolution: str = "2p0mm",
    ):
        """
        Get the nii directory path for a given subject, session and resolution.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type (kept for backward compat, unused in path).
            resolution (str): Resolution, default is "2p0mm".

        Returns:
            pathlib.Path: Directory path where BIDS-named nifti files are located.
        """
        glm_type_dir = (
            self.glmsingle_main_dir
            / f"sub-{fmt_sub(sub)}"
            / f"ses-{fmt_ses(ses)}"
            / f"space-T1w_res-{resolution}"
        )
        return glm_type_dir

    def read_shape(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """
        Get the shape of the betas data.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.

        Returns:
            tuple: The shape of the betas data.
        """
        R2_file = self.get_R2_path(sub, ses, glmtype, resolution)
        R2 = self.read_R2(sub, ses, glmtype, resolution)
        if R2 is None:
            nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
            raise FileNotFoundError(
                "Missing GLMsingle R2 file; cannot infer session volume shape. "
                f"Expected: {R2_file}. "
                f"Directory: {nii_dir}. "
                "Check that this subject/session was processed, and that 'glmtype' and 'resolution' match the output."
            )
        return R2.shape
    
    def get_session_betas_path(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
        zscore: bool = False,
    ):
        """
        Get the path to the betas file for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.
            resolution (str): Resolution, default is "2p0mm".

        Returns:
            pathlib.Path: Path to the betas file.
        """
        nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
        desc = "betasmdzscore" if zscore else "betasmd"
        betas_file = nii_dir / build_per_session_bids_nii(sub, ses, resolution, glmtype, desc)
        return betas_file

    def read_betas(  # by session
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
        zscore: bool = False,
    ):
        """
        Load and return the betas data for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.

        Returns:
            numpy.ndarray: Array containing the loaded betas data.
        """
        betas_file = self.get_session_betas_path(sub, ses, glmtype, resolution, zscore)
        if not betas_file.exists():
            raise DataNotFoundError(
                f"GLMsingle session betas not found: {betas_file} "
                f"(sub={sub}, ses={ses}, glmtype={glmtype}, resolution={resolution})"
            )
        return nib.load(betas_file).get_fdata()

    def _anatomy_fiducial_path(self, sub, resolution):
        """Path to the subject's T1w anatomy resampled to a given EPI grid."""
        sub_t = fmt_sub(sub)
        return (
            self.config.anatomy_root()
            / f"sub-{sub_t}"
            / "fiducial"
            / f"res-{resolution}"
            / f"sub-{sub_t}_ses-3Tanat_T1w_FS_T2BM_crop_resampled.nii.gz"
        )

    def read_affine(self, sub: int, resolution: str = "2p0mm"):
        """Affine matrix of the subject's T1w anatomy at the EPI grid.

        Each subject has one anatomical frame, but resampled to multiple
        EPI resolutions; the affine differs by ``resolution``.
        """
        return nib.load(self._anatomy_fiducial_path(sub, resolution)).affine

    def read_header(self, sub: int, resolution: str = "2p0mm"):
        """NIfTI header of the subject's T1w anatomy at the EPI grid."""
        return nib.load(self._anatomy_fiducial_path(sub, resolution)).header

    def get_meanvol_path(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """
        Get the path to the mean volume file for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.

        Returns:
            pathlib.Path: Path to the mean volume file.
        """
        nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
        meanvol_file = nii_dir / build_per_session_bids_nii(sub, ses, resolution, glmtype, "meanvol")
        return meanvol_file

    def read_meanvol(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """
        Load and return the mean volume data for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.

        Returns:
            numpy.ndarray: Array containing the loaded mean volume data.
        """

        meanvol_file = self.get_meanvol_path(sub, ses, glmtype, resolution)
        if not meanvol_file.exists():
            raise DataNotFoundError(
                f"GLMsingle mean volume not found: {meanvol_file} "
                f"(sub={sub}, ses={ses}, glmtype={glmtype}, resolution={resolution})"
            )
        return nib.load(meanvol_file).get_fdata()
        
    def get_R2_path(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """
        Get the path to the R2 file for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type, default is "TYPED_FITHRF_GLMDENOISE_RR".

        Returns:
            pathlib.Path: Path to the R2 file.
        """
        nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
        R2_file = nii_dir / build_per_session_bids_nii(sub, ses, resolution, glmtype, "R2")
        return R2_file

    def read_R2(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """
        Load and return the R2 data for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.

        Returns:
            numpy.ndarray: Array containing the loaded R2 data.
        """
        R2_file = self.get_R2_path(sub, ses, glmtype, resolution)
        if not R2_file.exists():
            raise DataNotFoundError(
                f"GLMsingle R2 map not found: {R2_file} "
                f"(sub={sub}, ses={ses}, glmtype={glmtype}, resolution={resolution})"
            )
        return nib.load(R2_file).get_fdata()
        
    def get_noiseceiling_path(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
        direction: str = "fw",
    ):
        """
        Get the path to the noise ceiling file for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type, default is "TYPED_FITHRF_GLMDENOISE_RR".
            direction (str): Video direction, default is "fw".

        Returns:
            pathlib.Path: Path to the noise ceiling file.
        """
        nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
        nc_file = nii_dir / build_per_session_bids_nii(sub, ses, resolution, glmtype, f"noiseceiling_dir-{direction}")
        return nc_file
    
    def read_noiseceiling(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
        direction: str = "fw",
    ):
        """
        Load and return the noise ceiling data for a given subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.
            direction (str): Video direction, default is "fw".

        Returns:
            numpy.ndarray: Array containing the loaded noise ceiling data.
        """
        nc_file = self.get_noiseceiling_path(sub, ses, glmtype, resolution, direction)
        if not nc_file.exists():
            raise DataNotFoundError(
                f"GLMsingle noise ceiling not found: {nc_file} "
                f"(sub={sub}, ses={ses}, glmtype={glmtype}, direction={direction})"
            )
        return nib.load(nc_file).get_fdata()

    def read_R2_mask(
        self,
        sub: int,
        ses: int,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
        threshold: float = 0.2,
    ):
        """
        Get a boolean mask of R2 data values that exceed the specified threshold.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.
            glmtype (str): GLM type.
            threshold (float): Threshold value, default is 0.2.

        Returns:
            numpy.ndarray (bool): Boolean array mask for the R2 data.
        """
        R2_file = self.get_R2_path(sub, ses, glmtype, resolution)
        R2 = self.read_R2(sub, ses, glmtype, resolution)
        if R2 is None:
            nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
            raise FileNotFoundError(
                "Missing GLMsingle R2 file; cannot compute R2 mask. "
                f"Expected: {R2_file}. "
                f"Directory: {nii_dir}."
            )
        R2_mask = R2 > threshold
        R2_mask = R2_mask.astype(bool)
        return R2_mask

    # ------------------------------------------------------------------
    # generic per-session map reader (any GLMsingle `desc` tag)
    # ------------------------------------------------------------------
    def get_session_map_path(self, sub, ses, desc,
                             glmtype="TYPED_FITHRF_GLMDENOISE_RR",
                             resolution="2p0mm"):
        """Path to any per-session GLMsingle map by its ``desc`` tag.

        Use this for the many maps that don't have a dedicated reader —
        e.g. ``HRFindex``, ``HRFindexrun``, ``FRACvalue``, ``glmbadness``,
        ``noisepool``, ``pcvoxels``, ``rrbadness``, ``scaleoffset``,
        ``xvaltrend``, ``FitHRFR2``, ``FitHRFR2run``.
        """
        nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
        return nii_dir / build_per_session_bids_nii(sub, ses, resolution, glmtype, desc)

    def read_session_map(self, sub, ses, desc,
                         glmtype="TYPED_FITHRF_GLMDENOISE_RR",
                         resolution="2p0mm"):
        """Read any per-session GLMsingle map as an ndarray.

        Sibling to :meth:`read_betas` / :meth:`read_R2` / :meth:`read_meanvol`,
        parameterised by the BIDS ``desc`` tag. See
        :meth:`list_session_descs` for what's available.
        """
        path = self.get_session_map_path(sub, ses, desc, glmtype, resolution)
        if not path.exists():
            raise DataNotFoundError(
                f"GLMsingle session map not found: {path} "
                f"(sub={sub}, ses={ses}, desc={desc}, glmtype={glmtype}, "
                f"resolution={resolution})"
            )
        return nib.load(path).get_fdata()

    def list_session_descs(self, sub, ses,
                           glmtype="TYPED_FITHRF_GLMDENOISE_RR",
                           resolution="2p0mm"):
        """List GLMsingle ``desc`` tags available for (sub, ses, glmtype, res)."""
        import re
        nii_dir = self.get_nii_dir_path(sub, ses, resolution=resolution)
        if not nii_dir.exists():
            return []
        model_entity = MODEL_ENTITY_MAP.get(glmtype, glmtype)
        pat = re.compile(rf"_model-{re.escape(model_entity)}_desc-(.+?)\.nii\.gz$")
        descs = set()
        for f in nii_dir.iterdir():
            m = pat.search(f.name)
            if m:
                descs.add(m.group(1))
        return sorted(descs)

    def get_video_betas_path(
        self,
        sub: int,
        video_num: int,
        direction: str = "fw",
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
        zscore: bool = False,
    ):
        """
        Get the path to the betas file for a specific video.

        Parameters:
            sub (int): Subject number.
            video_num (int): Video number.
            direction (str): Video direction, default is "fw".
            glmtype (str): GLM type.
            resolution (str): Resolution, default is "2p0mm".

        Returns:
            pathlib.Path: Path to the betas file for the specified video.
        """
        beta_dir = (
            self.video_betas_dir
            / f"sub-{fmt_sub(sub)}"
            / f"space-T1w_res-{resolution}"
            / direction
        )
        beta_file = beta_dir / build_per_video_bids_nii(sub, resolution, glmtype, video_num, zscore)
        return beta_file

    def read_video_betas(
        self,
        sub: int,
        video_num: int,
        direction: str = "fw",
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
        zscore: bool = False,
        average_repeat: bool = False,
    ):
        """
        Load and return the betas data for a specific video.

        Parameters:
            sub (int): Subject number.
            video_num (int): Video number.
            direction (str): Video direction, default is "fw".
            glmtype (str): GLM type.
            resolution (str): Resolution, default is "2p0mm".

        Returns:
            numpy.ndarray: ``(2, X, Y, Z)`` — one volume per repetition of
            this video. With ``average_repeat=True``, ``(X, Y, Z)``.
        """
        if zscore:
            beta_file = self.get_video_betas_path(
                sub, video_num, direction, glmtype, resolution, zscore=True
            )
        else:
            beta_file = self.get_video_betas_path(
                sub, video_num, direction, glmtype, resolution, zscore=False
            )

        if not beta_file.exists():
            raise DataNotFoundError(
                f"GLMsingle video betas not found: {beta_file} "
                f"(sub={sub}, video={video_num}, direction={direction}, "
                f"glmtype={glmtype}, resolution={resolution})"
            )
        beta = nib.load(beta_file).get_fdata()
        if average_repeat:
            beta = beta.mean(axis=0)
        return beta

    # ------------------------------------------------------------------
    # condition-level localizer betas (per_video store, Dur / fLoc subdirs)
    # ------------------------------------------------------------------
    def _condition_dir(self, sub, task, resolution):
        return (
            self.video_betas_dir
            / f"sub-{fmt_sub(sub)}"
            / f"space-T1w_res-{resolution}"
            / task
        )

    def get_condition_betas_path(
        self,
        sub: int,
        task: str,
        condition: str,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """Path to condition-level localizer betas in the per_video store.

        ``task`` is the localizer subdirectory ('Dur' or 'fLoc'; the fw/rv
        siblings hold the per-video main-task betas). ``condition`` is the
        verbatim desc prefix as returned by :meth:`list_conditions`, e.g.
        ``'cond-02_frames-3_'`` (Dur) or ``'adult_adult_vid_01_'`` (fLoc). Only
        z-scored betas are produced for these condition stores.
        """
        model_entity = MODEL_ENTITY_MAP.get(glmtype, glmtype)
        return self._condition_dir(sub, task, resolution) / (
            f"sub-{fmt_sub(sub)}_space-T1w_res-{resolution}"
            f"_model-{model_entity}_desc-{condition}betaszscore.nii.gz"
        )

    def read_condition_betas(
        self,
        sub: int,
        task: str,
        condition: str,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """Read condition-level localizer betas as ``(X, Y, Z, trials)``.

        Trials are on the last axis, unlike in :meth:`read_video_betas`. The
        values are z-scored per voxel over all 660 trials of ``ses-fLocDur``,
        so over both localizers: 0 is the session mean and not the baseline.
        For raw betas (percent signal change) use
        :meth:`LocalizerAccess.read_betas`.
        """
        path = self.get_condition_betas_path(
            sub, task, condition, glmtype, resolution
        )
        if not path.exists():
            raise DataNotFoundError(
                f"GLMsingle condition betas not found: {path} "
                f"(sub={sub}, task={task}, condition={condition}, "
                f"glmtype={glmtype}, resolution={resolution})"
            )
        return nib.load(path).get_fdata()

    def list_conditions(
        self,
        sub: int,
        task: str,
        glmtype: str = "TYPED_FITHRF_GLMDENOISE_RR",
        resolution: str = "2p0mm",
    ):
        """List condition desc prefixes available for (sub, task, glm, res).

        Returned strings feed :meth:`read_condition_betas` verbatim (they
        keep any trailing underscore the on-disk desc tag carries).
        """
        import re
        cond_dir = self._condition_dir(sub, task, resolution)
        if not cond_dir.exists():
            return []
        model_entity = MODEL_ENTITY_MAP.get(glmtype, glmtype)
        pat = re.compile(
            rf"_model-{re.escape(model_entity)}"
            rf"_desc-(.+?)betaszscore\.nii\.gz$"
        )
        conditions = set()
        for f in cond_dir.iterdir():
            m = pat.search(f.name)
            if m:
                conditions.add(m.group(1))
        return sorted(conditions)

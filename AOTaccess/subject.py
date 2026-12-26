"""``AOTSubject`` — the primary user-facing access object for one subject.

Binds a single subject id once and exposes a flat-voxel API anchored by a
per-subject brain mask. Composes the per-domain access classes (GLMsingle,
BIDS, ROI, ExpDesign, Preproc) plus the brain/discovery helpers, so callers
stop threading ``sub=...`` through every call:

    sub = AOTSubject(1)
    betas = sub.get_betas(ses=1, roi="V1v", nc_threshold=0.2)     # (n_trials, n_vox)
    run   = sub.get_run_betas(ses=1, run=1, roi="V1v")            # (72, n_vox)
    sub.to_nifti(prediction, "pred.nii.gz", roi="V1v")

The betas exist in three spaces, read by the same three methods:

* ``space="T1w"`` (default): the subject's volume, flat over the brain mask;
* ``space="fsnative"``: the subject's own surfaces, left then right vertices;
* ``space="fsLR"``: 170,494 HCP grayordinates, the same places in everyone.

    left = sub.get_betas(1, space="fsnative", hemi="L", roi="V1v")
    thalamus = sub.get_betas(1, space="fsLR", structure="THALAMUS_LEFT")

Values mean the same in each: ``zscore=False`` is percent signal change,
``zscore=True`` is z-scored per location over the session's 720 trials.
"""

import re
import warnings

import nibabel as nib
import numpy as np
import pandas as pd

from AOTaccess import discovery
from AOTaccess.anatomy_access import AnatomyAccess
from AOTaccess.bids_access import BidsAccess
from AOTaccess.brain import (
    compute_ncsnr_brain_mask,
    compute_r2_brain_mask,
    get_voxel_coordinates,
    to_nifti,
)
from AOTaccess.cifti_access import CiftiAccess
from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError, EmptyROIError
from AOTaccess.eyetracking_access import EyetrackingAccess
from AOTaccess.expdesign_access import ExpDesignAccess
from AOTaccess.glmsingle_access import MODEL_ENTITY_MAP, GLMSingleAccess
from AOTaccess.grayordinates import as_mask, normalize_hemi
from AOTaccess.naming import fmt_run, fmt_ses
from AOTaccess.physio_access import PhysioAccess
from AOTaccess.preproced_access import PreprocedAccess
from AOTaccess.roi_access import ROIAccess
from AOTaccess.surface_beta_access import SurfaceBetaAccess


# matches the trailing "NNNN_fw.mp4" or "NNNN_rv.mp4" in an events-tsv movie_file
_MOVIE_RE = re.compile(r"(\d{4})_(fw|rv)\.mp4$")

# Where the main-task betas can be read (see the module docstring).
_BETA_SPACES = ("T1w", "fsnative", "fsLR")

_TRIAL_COLUMNS = [
    "ses", "run", "trial", "video", "direction", "rep", "is_blank", "trial_nr", "beta_index",
]

# Allowed values for `default_mask` and how each maps to a working-set
# computation. The cortex_* variants delegate to ``read_gray_matter_mask``
# (anatomical, EPI grid); ``"ncsnr"`` / ``"r2"`` both delegate to the
# session-averaged NCSNR-monotonic mask. (``"r2"`` is kept as a synonym
# for "the GLMsingle-derived signal mask" — the underlying metric is now
# noise-ceiling, not type-D R², because NCSNR averages better across
# sessions and doesn't reward overfit voxels.)
_DEFAULT_MASK_CHOICES = {
    "cortex": "anatomical",
    "cortex_dil": "anatomical",
    "cortex_sm": "anatomical_soft",   # thresholded internally at 0.5
    "ncsnr": "signal",
    "r2": "signal",                   # alias for ncsnr-based signal mask
}


class AOTSubject:
    """Per-subject access object for the AOT dataset."""

    def __init__(self, sub, config=None, resolution="2p0mm",
                 glmtype="TYPED_FITHRF_GLMDENOISE_RR",
                 default_mask="cortex_dil"):
        """
        Parameters:
            sub (int | str): Subject identifier (e.g. ``1`` or ``"sub-001"``).
            config (Config): An explicit Config; otherwise default settings.
            resolution (str): EPI/T1w grid resolution, default ``"2p0mm"``.
                Concerns T1w data only: the fsnative and fsLR betas were
                sampled from the 1.25 mm volumes, whatever is given here.
            glmtype (str): GLMsingle model entity, default the full RR model.
            default_mask (str): The mask returned by
                :meth:`get_brain_mask` and used as the working set by every
                voxel-valued method when no ``roi``/``mask`` is passed.
                One of:

                * ``"cortex_dil"`` (**default**) — dilated FreeSurfer cortex
                  GM, ~100 k voxels at 2 mm. Keeps low-R² regions like the
                  DMN.
                * ``"cortex"`` — canonical FreeSurfer cortex GM, ~60 k.
                * ``"cortex_sm"`` — smoothed soft cortex mask, thresholded
                  at 0.5 to a boolean working set.
                * ``"ncsnr"`` — every voxel with betas, white matter and
                  subcortex included: session-averaged GLMsingle noise
                  ceiling > 0, ~200 k. See :meth:`get_glmsingle_ncsnr_mask`.
                * ``"r2"`` — alias for ``"ncsnr"`` (kept for backward
                  intent; the underlying metric is now NCSNR-averaged-
                  across-sessions, not type-D R²).
        """
        if default_mask not in _DEFAULT_MASK_CHOICES:
            raise ValueError(
                f"Unknown default_mask={default_mask!r}; "
                f"expected one of {sorted(_DEFAULT_MASK_CHOICES)}."
            )
        self.sub = sub
        self.resolution = resolution
        self.glmtype = glmtype
        self.default_mask = default_mask
        self.config = config if config is not None else Config()
        # Sub-accessors share the same Config.
        self.glmsingle = GLMSingleAccess(config=self.config)
        self.bids = BidsAccess(config=self.config)
        self.roi = ROIAccess(config=self.config)
        self.expdesign = ExpDesignAccess(config=self.config)
        self.preproced = PreprocedAccess(config=self.config)
        self.anatomy = AnatomyAccess(config=self.config)
        self.eyetracking = EyetrackingAccess(config=self.config)
        self.surface = SurfaceBetaAccess(config=self.config)
        self.cifti = CiftiAccess(config=self.config)
        self.physio = PhysioAccess(config=self.config)
        # Lazy caches.
        self._brain_mask = None
        self._affine = None
        self._header = None
        self._trial_table = None
        self._gm_mask_cache = {}                # keyed by variant
        self._ncsnr_mask_cache = {}             # keyed by threshold
        self._r2_mask_cache = {}                # keyed by ses
        self._mean_sd_cache = {}                # keyed by (space, ses)

    # ------------------------------------------------------------------
    # discovery (subject-scoped)
    # ------------------------------------------------------------------
    def sessions(self):
        """Sessions with main-task GLMsingle outputs (sorted)."""
        return discovery.sessions(self.sub, config=self.config)

    def runs(self, ses):
        """Runs present for one session."""
        return discovery.runs(self.sub, ses, config=self.config)

    def videos(self, direction="fw"):
        """Unique video ids with per-video betas for this subject."""
        return discovery.videos(
            self.sub, direction=direction,
            resolution=self.resolution, config=self.config,
        )

    # ------------------------------------------------------------------
    # brain geometry
    # ------------------------------------------------------------------
    def get_brain_mask(self):
        """Boolean 3-D brain mask for this subject (cached).

        Returns the mask implied by ``default_mask`` (chosen at
        construction). The default is ``"cortex_dil"`` — the dilated
        FreeSurfer cortex GM mask — so the standard working set is
        anatomical cortex including DMN regions.

        ``default_mask`` choices and what they return here:

        * ``"cortex"`` / ``"cortex_dil"`` → that GM variant (bool).
        * ``"cortex_sm"`` → the soft mask thresholded at 0.5 (bool).
        * ``"ncsnr"`` / ``"r2"`` → :meth:`get_glmsingle_ncsnr_mask` at
          its default threshold (session-averaged NCSNR-monotonic > 0).

        :meth:`get_glmsingle_r2_mask` and
        :meth:`get_glmsingle_ncsnr_mask` are always reachable as
        siblings for diagnostic comparisons, regardless of which mask is
        the configured default.
        """
        if self._brain_mask is None:
            self._brain_mask = self._compute_default_mask()
        return self._brain_mask

    def _compute_default_mask(self):
        """Resolve ``self.default_mask`` to a 3-D boolean array.

        Routes anatomical kinds through the cached
        :meth:`get_gray_matter_mask` and signal kinds through the cached
        :meth:`get_glmsingle_ncsnr_mask`, so repeated subject use shares
        the same arrays as direct calls. (The free-function dispatcher
        :func:`brain.compute_brain_mask` exists for callers without an
        :class:`AOTSubject`; it has the same recipe behaviour but no
        cache.)
        """
        if self.default_mask in ("cortex", "cortex_dil"):
            return self.get_gray_matter_mask(variant=self.default_mask)
        if self.default_mask == "cortex_sm":
            return self.get_gray_matter_mask(variant="cortex_sm") > 0.5
        if self.default_mask in ("ncsnr", "r2"):
            return self.get_glmsingle_ncsnr_mask()
        # _DEFAULT_MASK_CHOICES is validated in __init__; this is unreachable.
        raise ValueError(  # pragma: no cover
            f"Unknown default_mask={self.default_mask!r}"
        )

    def get_n_voxels(self):
        """Number of voxels in the brain mask."""
        return int(self.get_brain_mask().sum())

    def get_gray_matter_mask(self, variant="cortex"):
        """Cortex gray-matter mask on the subject's EPI grid.

        Reads the FreeSurfer cortex GM mask from
        ``anat-3T/<sub>/fiducial/res-{self.resolution}/...``. Return type
        follows the variant — boolean for the binary masks
        (``"cortex"``, ~60 k voxels; ``"cortex_dil"``, ~100 k) and float
        in ``[0, 1]`` for the smoothed soft mask (``"cortex_sm"``;
        threshold yourself before passing to a ``mask=`` selector).
        Cached per variant.

        The mask shares the EPI grid affine, so it drops in as a custom
        ``mask=`` on the voxel-valued methods:

        >>> betas = sub.get_betas(ses=1, mask=sub.get_gray_matter_mask())
        """
        if variant not in self._gm_mask_cache:
            self._gm_mask_cache[variant] = self.anatomy.read_gray_matter_mask(
                self.sub, resolution=self.resolution, variant=variant,
            )
        return self._gm_mask_cache[variant]

    def get_glmsingle_ncsnr_mask(self, threshold=0.0):
        """Session-averaged GLMsingle noise-ceiling mask (NCSNR-monotonic).

        Reads ``noiseceiling_dir-fw`` and ``noiseceiling_dir-rv`` for
        every main-task session present for this subject, averages
        across (session × direction), and thresholds. At the default
        threshold the result is **all voxels with data**, white matter and
        subcortex included, whether they respond reliably or not. This is
        the mask used when ``default_mask`` is ``"ncsnr"`` (or its synonym
        ``"r2"``).

        Cached per ``threshold``. See :func:`brain.compute_ncsnr_brain_mask`
        for the underlying derivation.

        Parameters:
            threshold (float): inclusion threshold on the averaged value.
                Raise it to select reliable voxels. Even voxels far from
                cortex average about 0.12, so low thresholds do little: for
                sub-001 at 2 mm, ``0`` keeps 207 k voxels, ``0.1`` still
                190 k and ``0.2`` 4 k.
        """
        if threshold not in self._ncsnr_mask_cache:
            self._ncsnr_mask_cache[threshold] = compute_ncsnr_brain_mask(
                self.sub,
                threshold=threshold,
                glmtype=self.glmtype,
                resolution=self.resolution,
                glmsingle=self.glmsingle,
                config=self.config,
            )
        return self._ncsnr_mask_cache[threshold]

    def get_glmsingle_r2_mask(self, ses=1):
        """Legacy single-session R² > 0 mask (diagnostic).

        Returns the boolean mask of voxels where GLMsingle's type-D R²
        is finite and positive in ``ses``. Kept reachable for
        backward-compatibility checks and for diagnostic plots against
        :meth:`get_glmsingle_ncsnr_mask`; **not** what the package uses
        as a default any more — NCSNR-based session averaging is more
        stable and doesn't reward overfit voxels.

        Cached per session.
        """
        if ses not in self._r2_mask_cache:
            self._r2_mask_cache[ses] = compute_r2_brain_mask(
                self.sub, ses=ses, resolution=self.resolution,
                glmtype=self.glmtype, glmsingle=self.glmsingle,
            )
        return self._r2_mask_cache[ses]

    @property
    def affine(self):
        """The subject-native (T1w) affine at this subject's resolution, cached."""
        if self._affine is None:
            self._affine = self.glmsingle.read_affine(
                self.sub, resolution=self.resolution,
            )
        return self._affine

    @property
    def header(self):
        """NIfTI header from the anatomical reference at this resolution, cached."""
        if self._header is None:
            self._header = self.glmsingle.read_header(
                self.sub, resolution=self.resolution,
            )
        return self._header

    def get_voxel_coordinates(self, roi=None, mask=None, atlas="wang_2015"):
        """Anatomical coords for voxels in ``brain ∩ (roi | mask | all)``."""
        return get_voxel_coordinates(self._resolve_mask(roi, mask, atlas), self.affine)

    def grayordinates(self):
        """The locations of ``space="fsLR"`` data, as :class:`Grayordinates`.

        Names structures, makes masks (``select``) and unfolds cortex to the
        full surface mesh (``to_mesh``). The axis is the same for everyone.
        """
        return self.cifti.grayordinates(self.sub)

    # ------------------------------------------------------------------
    # ROI selection
    # ------------------------------------------------------------------
    def get_available_rois(self):
        """ROIs of all atlases of which this subject has voxels or vertices."""
        return self.roi.rois(subject=self.sub)

    def get_roi_mask(self, query, atlas="wang_2015", cons=None, hemi=None):
        """A boolean 3-D mask from an ROI ``query``, restricted to the brain mask.

        ``query`` may be:

        * a single ROI name (``"V1v"``);
        * ``"all"`` — every ROI of ``atlas`` available for the subject;
        * a list of names / ``"all"`` — returns the **union** of all matches.

        The mask is on the grid of this object's betas. For masks on other grids
        use :meth:`~AOTaccess.roi_access.ROIAccess.read_mask`, for another voxel
        size of the betas ``AOTSubject(..., resolution=...)``. ``cons=None``
        takes the store's default for this atlas (see
        :meth:`~AOTaccess.roi_access.ROIAccess.mask_path`). ``hemi`` (``"L"``
        or ``"R"``) keeps one side; an ROI that exists on the other side only
        is then left out. An ROI without voxels raises EmptyROIError, or in a
        union is left out with a warning.

        The default brain mask is cortex. When it cuts away most of the ROI, as
        it does for subcortical ones, there is a warning, and a ValueError when
        nothing is left; build the subject with ``default_mask="ncsnr"`` to keep
        those.
        """
        names = self._resolve_roi_query(query, atlas)
        out, empty = None, []
        for name in names:
            if hemi is not None:
                on_disk = {h: self.roi.mask_path(self.sub, name, atlas, "T1w", self.resolution,
                                                 cons, h).exists() for h in "LR"}
                if any(on_disk.values()) and not on_disk[normalize_hemi(hemi)]:
                    continue
            try:
                m = self.roi.read_mask(
                    self.sub, name, atlas=atlas, space="T1w",
                    res=self.resolution, cons=cons, hemi=hemi,
                )
            except EmptyROIError as exc:
                empty.append(exc)
                continue
            out = m if out is None else (out | m)
        _report_empty(empty, found=out is not None)
        if out is None:
            raise DataNotFoundError(f"No ROIs matched query {query!r} (atlas={atlas!r}, hemi={hemi!r})")
        inside = out & self.get_brain_mask()
        if 2 * inside.sum() < out.sum():
            message = (
                f"Only {inside.sum()} of the {out.sum()} voxels of ROI {query!r} lie inside the "
                f"brain mask {self.default_mask!r}. For subcortical ROIs use "
                f"AOTSubject(..., default_mask='ncsnr').")
            if not inside.any():
                raise ValueError(f"Nothing selected. {message}")
            warnings.warn(message, stacklevel=2)
        return inside

    # ------------------------------------------------------------------
    # betas
    # ------------------------------------------------------------------
    def get_betas(self, ses, roi=None, mask=None, nc_threshold=None,
                  nc_direction="fw", *, space="T1w", hemi=None, structure=None,
                  atlas="wang_2015", zscore=False):
        """One session's GLMsingle betas as ``(n_trials, n_locations)``.

        Row ``i`` is the trial whose ``beta_index`` in :meth:`trial_table` is
        ``i``; blanks have no beta. Values are percent signal change, or with
        ``zscore=True`` z-scored per location over the session's 720 trials
        (population SD).

        Parameters:
            roi (str | list): ROI name(s) of ``atlas``, or ``"all"``; a list
                gives the union. In every space these are the subject's own
                labels.
            mask (bool array): Your own selection instead of ``roi``. T1w: a
                3-D volume or one value per brain-mask voxel. Elsewhere: one
                value per location that the call returns without it.
            nc_threshold (float): T1w only: keep voxels whose noise ceiling
                in this session (for ``nc_direction``) reaches it.
            space (str): ``"T1w"``: voxels of the brain mask, at this
                object's ``resolution``. ``"fsnative"``: left then right
                vertices of the subject's surfaces. ``"fsLR"``: the 170,494
                grayordinates described by :meth:`grayordinates`.
            hemi (str): ``"L"`` or ``"R"``, for fsnative and fsLR. In fsLR it
                also drops midline structures.
            structure (str | list): fsLR only: ``"cortex"``,
                ``"subcortex"`` or structure names such as
                ``"THALAMUS_LEFT"``.
            atlas (str): The atlas ``roi`` belongs to.
            zscore (bool): See above.

        Locations without data are NaN in every space, and zero is data. In
        T1w this concerns up to about 1 % of the default mask, which is
        anatomical. Outside T1w no brain mask is applied.
        """
        if nc_threshold is not None and space != "T1w":
            raise ValueError(f"nc_threshold needs space='T1w': there are no noise-ceiling maps in {space!r}")
        where = self._select_locations(space, hemi, structure, roi, mask, atlas)
        if space != "T1w":
            return self._read_trials(space, ses, where, zscore=zscore)
        betas = self.glmsingle.read_betas(
            self.sub, ses, glmtype=self.glmtype, resolution=self.resolution, zscore=zscore,
        )  # (X, Y, Z, n_trials)
        if nc_threshold is not None:
            nc = self.glmsingle.read_noiseceiling(
                self.sub, ses, glmtype=self.glmtype,
                resolution=self.resolution, direction=nc_direction,
            )
            where = where & (nc >= nc_threshold)
        return betas[where].T  # (n_voxels, n_trials) -> (n_trials, n_voxels)

    def get_video_betas(self, video, direction="fw", roi=None, mask=None,
                        average_repeats=False, *, space="T1w", hemi=None,
                        structure=None, atlas="wang_2015", zscore=True):
        """The betas of both viewings of one video, first viewing first.

        Shape ``(2, n_locations)``, or ``(n_locations,)`` with
        ``average_repeats=True``. The rows follow ``rep`` in
        :meth:`trial_table`. Both viewings of a video, in either direction,
        fell in the same session, usually in different runs. The z-score is
        the default here and is taken within the session. The other keywords
        are those of :meth:`get_betas`.

        T1w z-scores come from the per-video files. Raw T1w betas are taken
        out of the compressed session files, which takes several seconds a
        call (longer at 1.25 mm): for many videos, use :meth:`get_betas` with
        ``beta_index``.
        """
        where = self._select_locations(space, hemi, structure, roi, mask, atlas)
        if space == "T1w" and zscore:
            beta = self.glmsingle.read_video_betas(
                self.sub, video, direction=direction,
                glmtype=self.glmtype, resolution=self.resolution,
                zscore=True, average_repeat=average_repeats,
            )
            return beta[..., where]
        t = self.trial_table()
        t = t[(t.video == int(video)) & (t.direction == direction)]
        if t.empty:
            raise DataNotFoundError(
                f"sub={self.sub} has no main-task trial with video={video}, direction={direction!r}"
            )
        # the table is chronological, and so are the sessions and the rows in them
        betas = np.concatenate([
            self._read_trials(space, int(ses), where, rows.beta_index, zscore)
            for ses, rows in t.groupby("ses")
        ])
        return betas.mean(axis=0) if average_repeats else betas

    def get_run_betas(self, ses, run, roi=None, mask=None, *, space="T1w",
                      hemi=None, structure=None, atlas="wang_2015", zscore=True):
        """One run's betas in trial order, as ``(n_stim_trials, n_locations)``.

        Blank trials have no beta and are left out, which leaves 72 rows. The
        z-score is the default here; it is taken over the whole session, not
        the run. The other keywords are those of :meth:`get_betas`.
        """
        rows = self.trial_info(ses=ses, run=run)
        rows = rows[~rows.is_blank].reset_index(drop=True)
        where = self._select_locations(space, hemi, structure, roi, mask, atlas)
        if space != "T1w" or not zscore:
            return self._read_trials(space, ses, where, rows.beta_index, zscore)
        # T1w z-scores are stored per video: pick the matching repetition.
        out = np.empty((len(rows), int(where.sum())), dtype=np.float32)
        for i, r in enumerate(rows.itertuples(index=False)):
            both = self.glmsingle.read_video_betas(
                self.sub, int(r.video), direction=r.direction,
                glmtype=self.glmtype, resolution=self.resolution, zscore=True,
            )  # (2, X, Y, Z)
            out[i] = both[int(r.rep)][where]
        return out

    def _read_trials(self, space, ses, where, trials=None, zscore=False):
        """Some trials of a session at the selected locations, float32 ``(trials, locations)``.

        ``where`` comes from :meth:`_select_locations`, ``trials`` are
        ``beta_index`` values (default: all). Z-scoring is for fsnative and
        fsLR; the T1w store has files with z-scores.
        """
        if space == "T1w":
            return self._read_volume_trials(ses, where, trials)
        if zscore:
            mean, sd = self._session_mean_sd(space, ses, where)
        if space == "fsLR":
            betas = self.cifti.read_betas(self.sub, ses, trials=trials, locations=where)
        else:
            n_left = self.surface.n_vertices(self.sub, "L")
            betas = np.concatenate([
                self.surface.read_betas(self.sub, ses, hemi, trials=trials, vertices=part)
                for hemi, part in (("L", where[:n_left]), ("R", where[n_left:]))
                if part.any()
            ]).T
        if zscore:
            with np.errstate(divide="ignore", invalid="ignore"):
                betas -= mean
                betas /= sd
        return betas

    def _read_volume_trials(self, ses, where, trials):
        """Raw T1w betas of some trials (ascending), without holding the session in memory."""
        path = self.glmsingle.get_session_betas_path(
            self.sub, ses, self.glmtype, self.resolution)
        if not path.exists():
            raise DataNotFoundError(f"GLMsingle session betas not found: {path}")
        trials = np.asarray(trials, dtype=int)
        # The file is gzipped, so reaching a volume means unpacking all before
        # it. One open handle, read front to back, does that only once.
        dataobj = nib.load(path, keep_file_open=True).dataobj
        out = np.empty((len(trials), int(where.sum())), dtype=np.float32)
        for row, trial in enumerate(trials):
            out[row] = dataobj[..., int(trial)][where]
        return out

    def _session_mean_sd(self, space, ses, where):
        """Mean and population SD over the session's trials at some locations.

        Remembered per location, so going through many videos reads each
        session in full only once.
        """
        n = len(where)
        mean, sd, known = self._mean_sd_cache.setdefault(
            (space, fmt_ses(ses)), (np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool))
        )
        todo = np.flatnonzero(where & ~known)
        if todo.size:
            betas = self._read_trials(space, ses, where & ~known)
            for start in range(0, todo.size, 20_000):  # keeps the float64 copy small
                block = betas[:, start:start + 20_000].astype(np.float64)
                at = todo[start:start + 20_000]
                mean[at], sd[at] = block.mean(axis=0), block.std(axis=0)
            known[todo] = True
        return mean[where], sd[where]

    def get_noise_ceiling(self, ses, direction="fw", roi=None, mask=None, atlas="wang_2015"):
        """Per-session noise ceiling restricted to ``brain ∩ (roi | mask)``."""
        nc = self.glmsingle.read_noiseceiling(
            self.sub, ses, glmtype=self.glmtype,
            resolution=self.resolution, direction=direction,
        )
        return nc[self._resolve_mask(roi, mask, atlas)]

    # ------------------------------------------------------------------
    # generic per-session GLMsingle output reader (any `desc` tag)
    # ------------------------------------------------------------------
    def read_glmsingle_output(self, ses, desc, roi=None, mask=None, atlas="wang_2015"):
        """Read any per-session GLMsingle map by its BIDS ``desc`` tag.

        Use this for the many maps that don't have a dedicated method —
        ``HRFindex``, ``HRFindexrun``, ``FRACvalue``, ``glmbadness``,
        ``noisepool``, ``pcvoxels``, ``rrbadness``, ``scaleoffset``,
        ``xvaltrend``, ``FitHRFR2`` / ``FitHRFR2run``. The result is flat
        over ``brain ∩ (roi | mask)`` if the map has the same 3-D shape
        as the brain mask; otherwise the raw ndarray is returned (some
        maps are 4-D — e.g. ``betasmd`` itself).
        """
        data = self.glmsingle.read_session_map(
            self.sub, ses, desc, glmtype=self.glmtype, resolution=self.resolution,
        )
        bm = self.get_brain_mask()
        if data.shape == bm.shape:
            return data[self._resolve_mask(roi, mask, atlas)]
        # 4-D (per-trial) or other shape — return as-is.
        return data

    def available_glmsingle_outputs(self, ses):
        """List GLMsingle ``desc`` tags available for one session."""
        return self.glmsingle.list_session_descs(
            self.sub, ses, glmtype=self.glmtype, resolution=self.resolution,
        )

    # ------------------------------------------------------------------
    # subject-level discovery — videos and their sessions
    # ------------------------------------------------------------------
    def sessions_for_video(self, video, direction=None):
        """Sessions where this video appears in the subject's main-task design.

        Returns a sorted list of session ints. With ``direction``
        (``"fw"`` / ``"rv"``), restricts to that direction. Every subject saw
        each video twice in each direction, all four times in one session, so
        for the published data the list has one entry.
        """
        t = self.trial_table()
        t = t[~t.is_blank & (t.video == int(video))]
        if direction is not None:
            t = t[t.direction == direction]
        return sorted(set(int(s) for s in t.ses.tolist()))

    # ------------------------------------------------------------------
    # eye tracking
    # ------------------------------------------------------------------
    def get_trial_gaze(self, ses, run, trial, phase="movie", **kwargs):
        """Gaze samples of one trial for this subject.

        ``trial`` is the 0-based movie-event index — the ``trial`` column of
        :meth:`trial_table`, so the ``trial`` of a row can be passed straight
        in. Pass ``by="trial_nr"`` for the raw ``events.tsv`` trial number
        (which starts at 2). Returns a DataFrame with ``t`` in seconds from the
        phase onset plus the requested gaze columns; see
        :class:`AOTaccess.eyetracking_access.EyetrackingAccess.read_trial_gaze`.

        Blank trials have a movie phase too: 2.5 s in which no movie was drawn.
        If a trial has no onset for the requested phase, the whole trial is
        returned, with ``t`` counted from its start.
        """
        return self.eyetracking.read_trial_gaze(self.sub, ses, run, trial, phase=phase, **kwargs)

    def get_video_gaze(self, video, direction="fw", **kwargs):
        """Gaze for every recorded viewing of one (video, direction), as DataFrames.

        Pair them with the betas by ``gaze.attrs["rep"]``, the row of
        :meth:`get_video_betas`, and not by their place in the list: for 68
        clips of sub-006 one of the two viewings has no gaze.
        """
        return self.eyetracking.read_video_gaze(self.sub, video, direction=direction, **kwargs)

    def get_video_gaze_array(self, video, direction="fw", *, units="deg"):
        """Gaze resampled to the video frame grid, shape ``(2, 60, 2)``.

        Row ``i`` belongs to row ``i`` of :meth:`get_video_betas`; a viewing
        without gaze is NaN. Each frame holds the median gaze position of its
        valid samples, on the same 60-frame axis as per-frame video features; a
        frame without a valid sample, as during a blink, is NaN.
        """
        return self.eyetracking.read_video_gaze_array(
            self.sub, video, direction=direction, units=units)

    def has_eye_tracking(self):
        """``True`` if the eye-tracking derivative covers this subject."""
        return self.eyetracking.available() and bool(self.eyetracking.sessions(self.sub))

    # ------------------------------------------------------------------
    # heart and breathing
    # ------------------------------------------------------------------
    def get_trial_physio(self, ses, run, trial, **kwargs):
        """Pulse, breathing belt and heartbeats around one video.

        ``trial`` is the ``trial`` column of :meth:`trial_table`, as in
        :meth:`get_trial_gaze`. Returns ``(recording, beats)``, two DataFrames whose
        ``t`` is in seconds from the start of the video; see
        :meth:`AOTaccess.physio_access.PhysioAccess.read_trial_physio`.
        """
        return self.physio.read_trial_physio(self.sub, ses, run, trial, **kwargs)

    def get_cardiac_phase(self, ses, run, times=None, *, aligned=True, **kwargs):
        """Where in the heart cycle the videos of one run start, or any other times lie.

        Without ``times``: one value per trial, blank trials included, in the order of
        ``trial_info(ses, run)``. With ``times``: the phase at those times in ``t_scan``
        (seconds from the first volume), also in a localizer run. In rad, 0 at the
        steepest rise of the pulse at the finger; NaN where the beats around the moment
        are not good.

        ``aligned`` takes out the 0.25 s by which one of the two recording units is
        late, so that all sessions of the subject can be used together. ``False`` gives
        the phase as logged; never pool that over the units.
        """
        if times is None:
            name = "cardiac_phase_aligned_rad" if aligned else "cardiac_phase_rad"
            trials = self.physio.trials(self.sub, ses, run)
            return trials[name].to_numpy(dtype=float)
        return self.physio.cardiac_phase(
            self.sub, ses, run, times, aligned=aligned, **kwargs
        )

    def get_nuisance_regressors(self, ses, run, **kwargs):
        """Heartbeat and breathing regressors for the BOLD images of one run.

        One row per image of the preprocessed series by default; see
        :meth:`AOTaccess.physio_access.PhysioAccess.nuisance_regressors`.
        """
        return self.physio.nuisance_regressors(self.sub, ses, run, **kwargs)

    def has_physio(self):
        """``True`` if there are heart and breathing recordings of this subject."""
        return self.physio.available() and bool(self.physio.sessions(self.sub))

    # ------------------------------------------------------------------
    # trial table
    # ------------------------------------------------------------------
    def trial_table(self):
        """A DataFrame of every trial across this subject's main-task data.

        Columns: ``ses``, ``run``, ``trial`` (within-run index of the
        ``movie`` event, from 0, which is what :meth:`get_trial_gaze` takes),
        ``video`` (int) / ``direction`` (``"fw"``/``"rv"``)
        / ``rep`` (0 or 1, repetition index in the per-video file) for stim
        trials, all missing for blank trials, plus ``is_blank``,
        ``trial_nr`` (int; the trial's number in ``events.tsv``, from 2) and
        ``beta_index``.

        ``beta_index`` is the trial's row in :meth:`get_betas` for its session,
        in any space: the running count of non-blank movies, 0 to 719, missing
        for blanks. Like the other columns with gaps it is stored as float. A
        ValueError is raised when a session does not have as many non-blank
        movies as its betas file has trials, because the count would then
        point at the wrong trials without any sign of it.

        The table is built once and every call returns a copy, so you can sort
        or edit it freely. The ``rep`` field is computed by counting (video, direction)
        appearances in chronological order across all (ses, run) — so the
        first chronological appearance gets ``rep=0`` and the second gets
        ``rep=1``, matching the two timepoints of the per-video NIfTI.
        """
        if self._trial_table is None:
            self._trial_table = self._build_trial_table()
        return self._trial_table.copy()

    def trial_info(self, ses=None, run=None):
        """The rows of ``trial_table`` for one session and/or run.

        Raises DataNotFoundError when there is no such session or run.
        """
        t = self.trial_table()
        for name, value, fmt in (("ses", ses, fmt_ses), ("run", run, fmt_run)):
            if value is None:
                continue
            rows = t[t[name].map(fmt) == fmt(value)]
            if rows.empty:
                raise DataNotFoundError(
                    f"No main-task trials of sub={self.sub} with ses={ses}, run={run}; "
                    f"values of {name!r}: {t[name].unique().tolist()}")
            t = rows
        return t.reset_index(drop=True)

    def _build_trial_table(self):
        # main-task table only — skip localizer sessions
        sessions = [ses for ses in self.sessions() if isinstance(ses, int)]
        if not sessions:
            raise DataNotFoundError(
                f"No main-task sessions of sub={self.sub} found under {self.config.path('glmsingle')}")
        counts = {}
        rows = []
        for ses in sessions:
            beta_index = 0
            runs = self.runs(ses)
            for run in runs:
                events = self.bids.read_events_tsv(self.sub, ses, run)
                movies = [e for e in events if e.get("event_type") == "movie"]
                for trial_idx, e in enumerate(movies):
                    row = {"ses": ses, "run": run, "trial": trial_idx,
                           "video": None, "direction": None, "rep": None,
                           "is_blank": False, "trial_nr": int(e["trial_nr"]),
                           "beta_index": None}
                    mf = (e.get("movie_file") or "").strip()
                    if mf == "blank":
                        rows.append({**row, "is_blank": True})
                        continue
                    m = _MOVIE_RE.search(mf)
                    if not m:
                        continue
                    video, direction = int(m.group(1)), m.group(2)
                    rep = counts.get((video, direction), 0)
                    counts[(video, direction)] = rep + 1
                    rows.append({
                        **row, "video": video, "direction": direction,
                        "rep": rep, "beta_index": beta_index,
                    })
                    beta_index += 1
            self._check_trial_count(ses, runs, beta_index)
        return pd.DataFrame(rows, columns=_TRIAL_COLUMNS)

    def _check_trial_count(self, ses, runs, n_stim):
        """Raise when the events of a session do not fit its betas.

        Compares with the number of trials in the header of the first betas
        file present (every space holds the same trials), which costs about
        0.1 s. Without any betas file there is nothing to index.
        """
        files = (
            (self.glmsingle.get_session_betas_path(self.sub, ses, self.glmtype, self.resolution), -1),
            (self.surface.get_betas_path(self.sub, ses, "L"), -1),
            (self.cifti.get_betas_path(self.sub, ses), 0),
        )
        for path, axis in files:
            if path.exists():
                n_betas = nib.load(path).shape[axis]
                if n_betas != n_stim:
                    raise ValueError(
                        f"sub={self.sub} ses={ses}: the events of runs {runs} have {n_stim} "
                        f"non-blank movies, but {path} holds {n_betas} trials, so trials "
                        f"cannot be matched to betas."
                    )
                return

    def trial_data(self, gaze=True, behavior=True):
        """:meth:`trial_table` with what the subject did on each trial.

        ``gaze=True`` joins per-trial gaze summaries and quality measures,
        ``behavior=True`` the scanner memory task and the online behaviour.
        See :func:`AOTaccess.trial_data.build_trial_data` for the columns.
        """
        from AOTaccess.trial_data import build_trial_data
        return build_trial_data(self, gaze=gaze, behavior=behavior)

    # ------------------------------------------------------------------
    # PyTorch dataset wrapper
    # ------------------------------------------------------------------
    def to_torch_dataset(self, direction="fw", roi=None, mask=None,
                         average_repeats=True, videos=None, feature_fn=None,
                         dtype="float32", atlas="wang_2015"):
        """A ``torch.utils.data.Dataset`` over this subject's per-video betas.

        Each item is a dict with ``video`` (int), ``direction``, ``rep``
        (0/1 — or ``None`` if ``average_repeats=True``), and ``betas``
        (a ``torch`` tensor of shape ``(n_voxels,)``). Pass
        ``feature_fn=callable(video, direction)`` to attach per-video
        stimulus features alongside the betas (useful for paired
        ``(stimulus, response)`` training).

        Parameters:
            direction (str): ``"fw"`` or ``"rv"``.
            roi / mask: voxel selector (same as the other ``get_*`` methods).
            average_repeats (bool): If True, one item per video (mean of
                both repetitions); else two items per video (rep 0 / rep 1).
            videos (list[int] | None): Restrict to a subset (default: all
                videos with per-video betas for this subject + direction).
            feature_fn: Optional callable returning the stimulus payload.
            dtype (str): NumPy dtype the betas are cast to before tensoring.
            atlas (str): The atlas ``roi`` belongs to.

        Returns:
            torch.utils.data.Dataset: lazy — each ``__getitem__`` reads
            one per-video file.
        """
        try:
            import torch
            from torch.utils.data import Dataset
        except ImportError as exc:  # pragma: no cover - import-time only
            raise ImportError(
                "to_torch_dataset requires PyTorch; install with `pip install torch`."
            ) from exc

        if videos is None:
            videos = self.videos(direction=direction)
        voxel_mask = self._resolve_mask(roi, mask, atlas)
        subject = self

        class _AOTPerVideoDataset(Dataset):
            def __len__(self):
                return len(videos) if average_repeats else len(videos) * 2

            def __getitem__(self, idx):
                if average_repeats:
                    v = videos[idx]
                    rep = None
                    beta = subject.get_video_betas(
                        v, direction=direction, mask=voxel_mask,
                        average_repeats=True,
                    )
                else:
                    v = videos[idx // 2]
                    rep = idx % 2
                    both = subject.get_video_betas(
                        v, direction=direction, mask=voxel_mask,
                    )
                    beta = both[rep]
                sample = {
                    "video": int(v),
                    "direction": direction,
                    "rep": rep,
                    "betas": torch.from_numpy(beta.astype(dtype)),
                }
                if feature_fn is not None:
                    sample["features"] = feature_fn(v, direction)
                return sample

        return _AOTPerVideoDataset()

    # ------------------------------------------------------------------
    # writing values back to files
    # ------------------------------------------------------------------
    def to_nifti(self, flat_values, output_path=None, roi=None, mask=None, atlas="wang_2015"):
        """Write a 1-D voxel vector back as a 3-D NIfTI on the subject grid.

        ``flat_values`` must live over the same mask the data was selected
        with (the brain mask by default, or the resolved ``roi``/``mask``).
        Voxels outside it are written as 0, unlike in :meth:`to_cifti` and
        :meth:`to_gifti`, which write NaN there.
        """
        m = self._resolve_mask(roi, mask, atlas)
        return to_nifti(
            flat_values, m, self.affine,
            output_path=output_path, header=self.header,
        )

    def to_cifti(self, values, output_path=None, names=None, structure=None,
                 hemi=None, roi=None, mask=None, atlas="wang_2015"):
        """fsLR values as a dense-scalar CIFTI image, written when a path is given.

        ``values`` is ``(n_locations,)`` or ``(n_maps, n_locations)`` over the
        same selection as ``get_betas(space="fsLR", ...)`` with these keywords;
        all other grayordinates become NaN. ``names`` labels the maps. End the
        path in ``.dscalar.nii``.
        """
        where = self._select_locations("fsLR", hemi, structure, roi, mask, atlas)
        return self.grayordinates().to_cifti(values, output_path, names=names, mask=where)

    def to_gifti(self, values, output_path=None, hemi=None, names=None, roi=None,
                 mask=None, *, space="fsnative", structure=None, atlas="wang_2015"):
        """Surface values of one hemisphere as a GIFTI image, written when a path is given.

        ``values`` is ``(n_locations,)`` or ``(n_maps, n_locations)`` over the
        same selection as :meth:`get_betas` with these keywords, made either
        for this hemisphere or for both; in the latter case only this
        hemisphere's part is used. The image covers the full mesh (fsnative,
        or fsLR 59k with its medial wall), NaN where there is no value; that is
        everywhere when an ROI exists in the other hemisphere only. End the
        path in ``.func.gii``.
        """
        if space not in ("fsnative", "fsLR"):
            raise ValueError(f"to_gifti needs space='fsnative' or 'fsLR', got {space!r}")
        hemi = normalize_hemi(hemi)
        values = np.atleast_2d(np.asarray(values, dtype=np.float32))
        # The length of a mask tells whether it was made for this hemisphere or for both.
        one_sided = (mask is not None
                     and len(mask) == self._select_locations(space, hemi, structure).sum())
        both = self._select_locations(
            space, hemi if one_sided else None, structure, roi, mask, atlas)
        if space == "fsLR" and not (both & self.grayordinates().select("cortex")).any():
            raise ValueError(f"No cortex in this selection (structure={structure!r}, roi={roi!r})")
        here = both & self._select_locations(space, hemi)
        where = here if values.shape[1] == here.sum() else both
        if values.shape[1] != where.sum():
            raise ValueError(
                f"values {values.shape} do not fit this selection of {here.sum()} locations in "
                f"hemisphere {hemi}, {both.sum()} in both"
            )
        full = np.full((len(values), len(where)), np.nan, dtype=np.float32)
        full[:, where] = values
        if space == "fsLR":
            full = self.grayordinates().to_mesh(full, hemi)
        else:
            full = full[:, self._select_locations(space, hemi)]
        img = _to_gifti_image(full, hemi, names)
        if output_path is not None:
            nib.save(img, str(output_path))
        return img

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _resolve_roi_query(self, query, atlas="wang_2015"):
        """Flatten an ROI query into a list of distinct ROI names.

        ``"all"`` expands to the ROIs of the requested atlas that the
        subject has.
        """
        if isinstance(query, str):
            if query == "all":
                return self.roi.atlas_rois(atlas, subject=self.sub)
            return [query]
        if isinstance(query, (list, tuple, set)):
            seen, out = set(), []
            for q in query:
                for name in self._resolve_roi_query(q, atlas):
                    if name not in seen:
                        seen.add(name)
                        out.append(name)
            return out
        raise TypeError(
            f"ROI query must be str or list/tuple/set, got {type(query).__name__}"
        )

    def _select_locations(self, space, hemi=None, structure=None, roi=None,
                          mask=None, atlas="wang_2015"):
        """The locations a call asks for, as a boolean array over all of ``space``.

        T1w: 3-D, within the brain mask. fsnative: left then right vertices.
        fsLR: the grayordinates.
        """
        if space not in _BETA_SPACES:
            raise ValueError(f"Unknown space {space!r}; expected one of {_BETA_SPACES}")
        if structure is not None and space != "fsLR":
            raise ValueError("structure needs space='fsLR'")
        if space == "T1w":
            if hemi is not None:
                raise ValueError(
                    "hemi needs space='fsnative' or 'fsLR'; in T1w pass "
                    "mask=get_roi_mask(roi, hemi=...)"
                )
            return self._resolve_mask(roi, mask, atlas)
        if roi is not None and mask is not None:
            raise ValueError("Pass either `roi` or `mask`, not both.")
        if MODEL_ENTITY_MAP.get(self.glmtype, self.glmtype) != "TYPED":
            raise ValueError(f"{space} betas exist only for the TYPED GLM, not {self.glmtype}")

        if space == "fsLR":
            where = self.grayordinates().select(structure, hemi)
        else:
            n = [self.surface.n_vertices(self.sub, h) for h in "LR"]
            keep = "LR" if hemi is None else normalize_hemi(hemi)
            where = np.repeat([h in keep for h in "LR"], n)
        if roi is not None:
            names = self._resolve_roi_query(roi, atlas)
            if not names:
                raise DataNotFoundError(f"No ROIs matched query {roi!r}")
            if space == "fsLR":
                where &= self.roi.read_cifti_mask(names, self.grayordinates(), atlas, self.sub)
            else:
                where &= self._fsnative_roi(names, atlas, n)
        if mask is not None:
            mask = as_mask(mask)
            if mask.shape != (int(where.sum()),):
                raise ValueError(
                    f"mask shape {mask.shape} does not match the {int(where.sum())} "
                    f"locations of this selection"
                )
            where[np.flatnonzero(where)] = mask
        if not where.any():
            raise ValueError(
                f"Nothing selected (space={space!r}, hemi={hemi!r}, structure={structure!r}, roi={roi!r})"
            )
        return where

    def _fsnative_roi(self, names, atlas, n_vertices):
        """Union of ROI surface labels over left then right vertices.

        An ROI may exist in one hemisphere only (the Glasser and some Rosenke
        ones do), so a missing label is an error only when both are missing.
        """
        out, empty = [np.zeros(n, dtype=bool) for n in n_vertices], []
        for name in names:
            paths = [self.roi.surface_label_path(self.sub, name, h, atlas=atlas) for h in "LR"]
            if not any(p.exists() for p in paths):
                raise DataNotFoundError(f"ROI surface label not found in either hemisphere: {paths[0]}")
            found = False
            for hemi, path, side in zip("LR", paths, out):
                if not path.exists():
                    continue
                try:
                    label = np.asarray(self.roi.read_surface_label(self.sub, name, hemi, atlas=atlas))
                except EmptyROIError as exc:
                    problem = exc
                    continue
                found = True
                if label.shape != side.shape:
                    raise ValueError(
                        f"{path} has {label.shape} vertices, the betas have {side.shape}"
                    )
                side |= label > 0
            if not found:
                empty.append(problem)
        _report_empty(empty, found=len(empty) < len(names))
        return np.concatenate(out)

    def _resolve_mask(self, roi, mask, atlas="wang_2015"):
        """Resolve ``roi``/``mask`` to a 3-D bool array restricted to the brain."""
        bm = self.get_brain_mask()
        if roi is None and mask is None:
            return bm
        if roi is not None and mask is not None:
            raise ValueError("Pass either `roi` or `mask`, not both.")
        if roi is not None:
            out = self.get_roi_mask(roi, atlas=atlas)  # already intersected with bm
        else:
            mask = as_mask(mask)
            if mask.shape == bm.shape:
                out = mask & bm
            elif mask.shape == (int(bm.sum()),):
                # flat mask over brain — expand back to a 3-D mask
                out = np.zeros_like(bm)
                out[bm] = mask
            else:
                raise ValueError(
                    f"mask shape {mask.shape} doesn't match the brain grid {bm.shape} "
                    f"or a flat-within-brain ({int(bm.sum())},)."
                )
        if not out.any():
            raise ValueError(
                f"Nothing selected inside the brain mask {self.default_mask!r}. "
                f"For subcortical voxels use AOTSubject(..., default_mask='ncsnr')."
            )
        return out


def _report_empty(empty, found):
    """Raise the first of these EmptyROIErrors, or only warn if other ROIs were found."""
    if empty and not found:
        raise empty[0]
    if empty:
        warnings.warn("Left out: " + "\n".join(map(str, empty)), stacklevel=3)


def _to_gifti_image(values, hemi, names=None):
    """``(n_maps, n_vertices)`` values of hemisphere ``'L'``/``'R'`` as a GiftiImage."""
    if names is None:
        names = [f"map-{i}" for i in range(len(values))]
    elif isinstance(names, str):
        names = [names]
    if len(names) != len(values):
        raise ValueError(f"{len(names)} names for {len(values)} maps")
    gifti = nib.gifti
    return gifti.GiftiImage(
        meta=gifti.GiftiMetaData(
            AnatomicalStructurePrimary="CortexLeft" if hemi == "L" else "CortexRight"
        ),
        darrays=[
            gifti.GiftiDataArray(
                data, intent="NIFTI_INTENT_NONE", datatype="NIFTI_TYPE_FLOAT32",
                meta=gifti.GiftiMetaData(Name=str(name)),
            )
            for name, data in zip(names, values)
        ],
    )

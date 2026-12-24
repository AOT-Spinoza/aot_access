"""The HCP-space (CIFTI) betas of the main task.

One dense-scalar file per session under ``glmsingle/cifti``: 720 trials by
170,494 grayordinates (fsLR 59k cortex plus 1.6 mm subcortex), in raw percent
signal change. NaN means no data; zero is data. The files are uncompressed, so
reads go through a memory map and only the requested part ends up in memory::

    cifti = CiftiAccess()
    space = cifti.grayordinates(3)
    thalamus = cifti.read_betas(3, 1, locations=space.select("THALAMUS_LEFT"))
    first_ten = cifti.read_betas(3, 1, trials=range(10))     # (10, 170494)

These betas were resampled from the 1.25 mm GLMsingle volumes; there is no
2 mm version of them.
"""

import csv

import nibabel as nib
import numpy as np

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.grayordinates import Grayordinates
from AOTaccess.naming import fmt_ses, fmt_sub


def take_betas(betas, trials=None, locations=None):
    """A float32 copy of part of a (memory-mapped) ``(trials, locations)`` array.

    Parameters:
        betas (array): ``(n_trials, n_locations)``.
        trials: Zero-based row numbers in the order wanted, or a boolean
            array of length ``n_trials``. The ``beta_index`` column of
            :meth:`AOTSubject.trial_table` fits here once blanks are dropped.
        locations (bool array): One value per location.
    """
    n_trials, n_locations = betas.shape
    if trials is not None:
        trials = np.atleast_1d(np.asarray(trials))
        if trials.dtype == bool:
            if trials.shape != (n_trials,):
                raise ValueError(f"Boolean trials must have shape ({n_trials},), got {trials.shape}")
            trials = np.flatnonzero(trials)
        # NaN (the beta_index of a blank) fails both comparisons
        if not np.all((trials >= 0) & (trials < n_trials) & (trials == np.floor(trials))):
            raise ValueError(f"trials must be whole numbers from 0 to {n_trials - 1}")
        trials = trials.astype(int)
    if locations is not None:
        locations = np.asarray(locations)
        if locations.dtype != bool or locations.shape != (n_locations,):
            raise ValueError(
                f"locations must be a boolean array of shape ({n_locations},), "
                f"got {locations.dtype} {locations.shape}"
            )
    if trials is None and locations is None:
        return np.array(betas, dtype=np.float32)
    if locations is None:
        out = betas[trials]
    elif trials is None:
        out = betas[:, locations]
    else:
        out = betas[np.ix_(trials, np.flatnonzero(locations))]
    return np.asarray(out, dtype=np.float32)


def read_trial_rows(path):
    """Rows of a ``trials.tsv`` as string dictionaries, checked to be in frame order."""
    if not path.exists():
        raise DataNotFoundError(f"Trial table not found: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows or any(r.get("frame_index_zero_based") != str(i) for i, r in enumerate(rows)):
        raise ValueError(f"Trial table is empty or its frame order is not 0, 1, 2, ...: {path}")
    return rows


class CiftiAccess:
    """Reads the 170k main-task betas (``glmsingle/cifti``)."""

    def __init__(self, root_dir=None, config=None):
        """
        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self.cifti_dir = self.config.path("glmsingle") / "cifti"
        self._grayordinates = None
        self._dataobjs = {}  # path -> array proxy; parsing a header takes 0.6 s

    def _func_path(self, sub, ses, suffix):
        sub, ses = f"sub-{fmt_sub(sub)}", f"ses-{fmt_ses(ses)}"
        return self.cifti_dir / sub / ses / "func" / f"{sub}_{ses}_task-AOT_{suffix}"

    def get_betas_path(self, sub, ses):
        """Path to one session's ``.dscalar.nii``."""
        return self._func_path(sub, ses, "space-fsLR_den-170k_desc-betas_bold.dscalar.nii")

    def get_trials_path(self, sub, ses):
        """Path to the table naming the video behind each map of a session."""
        return self._func_path(sub, ses, "desc-betas_trials.tsv")

    def grayordinates(self, sub):
        """The location axis of these files, as :class:`Grayordinates` (cached).

        All subjects and sessions share one axis. It is read from the first
        session found for ``sub``; every file opened afterwards is checked
        against it.
        """
        if self._grayordinates is None:
            sub_dir = self.cifti_dir / f"sub-{fmt_sub(sub)}"
            paths = sorted(sub_dir.glob("ses-*/func/*_desc-betas_bold.dscalar.nii"))
            if not paths:
                raise DataNotFoundError(f"No CIFTI betas found under {sub_dir}")
            self._open(paths[0])
        return self._grayordinates

    def _open(self, path):
        """Array proxy of a betas file, after checking its location axis."""
        if path not in self._dataobjs:
            if not path.exists():
                raise DataNotFoundError(f"CIFTI betas not found: {path}")
            img = nib.load(path)
            space = Grayordinates(img.header.get_axis(1))
            if self._grayordinates is None:
                self._grayordinates = space
            elif space != self._grayordinates:
                raise ValueError(f"The locations of {path} differ from those of the other CIFTI betas")
            self._dataobjs[path] = img.dataobj
        return self._dataobjs[path]

    def read_betas(self, sub, ses, trials=None, locations=None):
        """Raw betas (percent signal change) as float32 ``(n_trials, n_locations)``.

        Parameters:
            trials: Which of the session's trials, as zero-based map numbers
                in the order wanted (or a boolean array). Default all 720.
            locations (bool array): Which grayordinates, as returned by
                :meth:`Grayordinates.select`. Default all 170,494.
        """
        return take_betas(np.asanyarray(self._open(self.get_betas_path(sub, ses))), trials, locations)

    def read_trials(self, sub, ses):
        """The session's trial table: one dictionary of strings per map, in map order."""
        return read_trial_rows(self.get_trials_path(sub, ses))

"""The fsnative surface betas of the main task and their trial tables.

One pair of MGH files per session on the subject's own FreeSurfer surfaces, in
raw percent signal change::

    surface = SurfaceBetaAccess()
    left = surface.read_betas(3, 1, "L")                     # (vertices, 720)
    three = surface.read_betas(3, 1, "L", trials=[0, 5, 9])  # (vertices, 3)
    trials = surface.read_trials(3, 1)                       # 720 dictionaries

NaNs and zeros are passed on as stored. MGH is only a container here: its
affine is not surface geometry; take vertices and faces from the FreeSurfer
surfaces. The betas were sampled from the 1.25 mm GLMsingle volumes.

Every read checks that the session's manifest is complete and belongs to the
subject and session asked for. With ``verify=True`` the size and SHA256 of the
file being read are checked against that manifest too. No files are written.
"""

import hashlib
import json
from pathlib import Path
import re

import nibabel as nib
import numpy as np

from AOTaccess.cifti_access import read_trial_rows, take_betas
from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.grayordinates import normalize_hemi
from AOTaccess.naming import fmt_ses, fmt_sub


_STORE = "surface/fsnative_res-1p25mm_projfrac-avg-0-1-0p1_trilinear_v1"
_OUTPUTS = ("lh.betas.mgh", "rh.betas.mgh", "trials.tsv")
_N_TRIALS = 720


class SurfaceBetaAccess:
    """Reads the fsnative main-task betas."""

    def __init__(self, root_dir=None, config=None, verify=False):
        """
        Parameters:
            root_dir: A dataset root, as for every other access class. The
                folder that directly holds the ``sub-*`` directories of this
                store is recognised and accepted too.
            config (Config): An explicit Config; takes precedence over root_dir.
            verify (bool): Check size and SHA256 of each file that is read.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self.surface_dir = self.config.path("glmsingle") / _STORE
        if config is None and root_dir is not None and not self.surface_dir.is_dir():
            if any(Path(root_dir).glob("sub-*")):
                self.surface_dir = Path(root_dir)
        self.verify = verify
        self._n_vertices = {}

    def get_session_dir_path(self, sub, ses):
        """Return the path for a subject and session, without reading files."""
        sub_id, ses_id = fmt_sub(sub), fmt_ses(ses)
        if not re.fullmatch(r"[A-Za-z0-9]+", sub_id) or not re.fullmatch(r"[A-Za-z0-9]+", ses_id):
            raise ValueError("Invalid subject or session identifier")
        return self.surface_dir / f"sub-{sub_id}" / f"ses-{ses_id}"

    @staticmethod
    def _betas_name(hemi):
        return "lh.betas.mgh" if normalize_hemi(hemi) == "L" else "rh.betas.mgh"

    def get_betas_path(self, sub, ses, hemi):
        """Return the MGH path for ``hemi`` ('L'/'R' or 'lh'/'rh')."""
        return self.get_session_dir_path(sub, ses) / self._betas_name(hemi)

    def n_vertices(self, sub, hemi):
        """Vertices of one of the subject's hemispheres, from its first session (cached)."""
        name = self._betas_name(hemi)
        key = (fmt_sub(sub), name)
        if key not in self._n_vertices:
            sub_dir = self.surface_dir / f"sub-{fmt_sub(sub)}"
            paths = sorted(sub_dir.glob(f"ses-*/{name}"))
            if not paths:
                raise DataNotFoundError(f"No surface betas found: {sub_dir}/ses-*/{name}")
            self._n_vertices[key] = nib.load(paths[0]).shape[0]
        return self._n_vertices[key]

    def read_manifest(self, sub, ses):
        """Read the session manifest and check its identity and completeness.

        Raises ValueError for an incomplete or mismatched manifest. Inputs
        listed by the exporter are provenance only and are not opened.
        """
        directory = self.get_session_dir_path(sub, ses)
        path = directory / "manifest.json"
        if not path.exists():
            raise DataNotFoundError(f"Surface manifest not found: {path}")
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid surface manifest: {path}")
        identity = manifest.get("identity")
        if (
            not isinstance(identity, dict)
            or identity.get("subject") != directory.parent.name
            or identity.get("session") != directory.name
        ):
            raise ValueError(f"Surface manifest identity mismatch: {path}")
        outputs = manifest.get("outputs")
        if not isinstance(outputs, dict):
            raise ValueError(f"Incomplete surface manifest outputs: {path}")
        for name in _OUTPUTS:
            entry = outputs.get(name)
            if (
                not isinstance(entry, dict)
                or type(entry.get("size_bytes")) is not int
                or entry["size_bytes"] <= 0
                or not isinstance(entry.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None
            ):
                raise ValueError(f"Incomplete surface manifest output {name}: {path}")
        return manifest

    def _checked_path(self, sub, ses, name):
        """Path of one output, after the manifest (and optional checksum) checks."""
        entry = self.read_manifest(sub, ses)["outputs"][name]
        path = self.get_session_dir_path(sub, ses) / name
        if not path.is_file():
            raise DataNotFoundError(f"Surface output not found: {path}")
        if self.verify:
            if path.stat().st_size != entry["size_bytes"]:
                raise ValueError(f"Surface output size mismatch: {path}")
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Surface output SHA256 mismatch: {path}")
        return path

    def read_betas(self, sub, ses, hemi, as_proxy=False, trials=None, vertices=None):
        """Read one hemisphere as float32 ``(vertices, trials)``.

        Parameters:
            hemi (str): ``'L'``/``'R'`` or ``'lh'``/``'rh'``.
            as_proxy (bool): Return nibabel's lazy ``(vertices, 1, 1, 720)``
                array proxy instead; slice it as ``proxy[:, 0, 0, :]``.
            trials: Which of the 720 trials, as zero-based frame numbers in
                the order wanted (or a boolean array). Default all.
            vertices (bool array): Which vertices. Default all.
        """
        if as_proxy and (trials is not None or vertices is not None):
            raise ValueError("A proxy covers the whole file; slice it instead of passing trials/vertices")
        path = self._checked_path(sub, ses, self._betas_name(hemi))
        img = nib.load(path)
        if len(img.shape) != 4 or img.shape[0] <= 0 or img.shape[1:] != (1, 1, _N_TRIALS):
            raise ValueError(f"Invalid surface beta shape {img.shape}: {path}")
        if as_proxy:
            return img.dataobj
        return take_betas(np.asanyarray(img.dataobj)[:, 0, 0, :].T, trials, vertices).T

    def read_trials(self, sub, ses):
        """Return 720 TSV rows as dictionaries of strings in frame order."""
        path = self._checked_path(sub, ses, "trials.tsv")
        rows = read_trial_rows(path)
        if len(rows) != _N_TRIALS:
            raise ValueError(f"Expected {_N_TRIALS} trials, found {len(rows)}: {path}")
        return rows

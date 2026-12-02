"""Read-only access to fsnative surface betas and their trial metadata.

Example::

    from AOTaccess.surface_beta_access import SurfaceBetaAccess
    surface = SurfaceBetaAccess()  # or root_dir='/path/to/surface/store'
    proxy = surface.read_betas(3, 1, 'lh', as_proxy=True)
    betas = surface.read_betas(3, 1, 'lh')  # (vertices, 720)
    trials = surface.read_trials(3, 1)  # list of TSV dictionaries

``root_dir`` is the directory containing ``sub-*`` directories, not the
whole AOT dataset. Every read checks manifest completeness and identity. By
default it also streams all three output files to check size and SHA256; pass
``verify=False`` at construction to skip those expensive integrity checks.
The manifest is not a cryptographic signature, and files must not be modified
concurrently with reading. No files are written by this module.

A proxy is nibabel's native four-dimensional (vertices, 1, 1, 720) dataobj;
materialized arrays are two-dimensional. NaNs and zeros are not masked or
changed. MGH is used as a container, and its affine is *not* surface geometry;
obtain vertices and topology from the corresponding FreeSurfer surfaces.
"""

import csv
import hashlib
import json
from pathlib import Path
import re

import nibabel as nib
import numpy as np

from AOTaccess.errors import DataNotFoundError
from AOTaccess.naming import fmt_ses, fmt_sub


DEFAULT_ROOT = Path(
    "/research/FGB-CognitivePsychology-Knapen/shared/2024/visual/AOT/"
    "derivatives/glmsingle/surface/"
    "fsnative_res-1p25mm_projfrac-avg-0-1-0p1_trilinear_v1"
)
_OUTPUTS = ("lh.betas.mgh", "rh.betas.mgh", "trials.tsv")


class SurfaceBetaAccess:
    """Accessor for one surface-beta store; no export or geometry operations.

    Args:
        root_dir: Store root containing ``sub-*/ses-*``. Defaults to the
            shared fsnative 1.25 mm projfrac-avg store.
        verify: Verify size and SHA256 of *all* outputs on each read (default
            True). False still requires a complete, matching manifest.
    """

    def __init__(self, root_dir=None, verify=True):
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_ROOT
        self.verify = verify

    def get_session_dir_path(self, sub, ses):
        """Return the path for a subject and session, without reading files."""
        sub_id, ses_id = fmt_sub(sub), fmt_ses(ses)
        if not re.fullmatch(r"[A-Za-z0-9]+", sub_id) or not re.fullmatch(
            r"[A-Za-z0-9]+", ses_id
        ):
            raise ValueError("Invalid subject or session identifier")
        return self.root_dir / f"sub-{sub_id}" / f"ses-{ses_id}"

    @staticmethod
    def _hemi(hemi):
        if hemi not in ("lh", "rh"):
            raise ValueError("hemi must be 'lh' or 'rh'")
        return hemi

    def get_betas_path(self, sub, ses, hemi):
        """Return the MGH path for ``hemi`` ('lh' or 'rh')."""
        return self.get_session_dir_path(sub, ses) / f"{self._hemi(hemi)}.betas.mgh"

    def read_manifest(self, sub, ses):
        """Read and validate the session manifest and, optionally, all outputs.

        Raises ValueError for incomplete/mismatched manifests or corrupt files,
        and DataNotFoundError for missing files. Inputs listed by the exporter
        are provenance only and are not opened or verified.
        """
        directory = self.get_session_dir_path(sub, ses)
        path = directory / "manifest.json"
        try:
            with path.open(encoding="utf-8") as f:
                manifest = json.load(f)
        except FileNotFoundError as exc:
            raise DataNotFoundError(f"Surface manifest not found: {path}") from exc
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid surface manifest: {path}")
        identity = manifest.get("identity")
        if not isinstance(identity, dict) or identity.get("subject") != directory.parent.name or identity.get("session") != directory.name:
            raise ValueError(f"Surface manifest identity mismatch: {path}")
        outputs = manifest.get("outputs")
        if not isinstance(outputs, dict):
            raise ValueError(f"Incomplete surface manifest outputs: {path}")
        for name in _OUTPUTS:
            entry = outputs.get(name)
            if (not isinstance(entry, dict)
                or type(entry.get("size_bytes")) is not int
                or entry["size_bytes"] <= 0
                or not isinstance(entry.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None):
                raise ValueError(f"Incomplete surface manifest output {name}: {path}")
            output = directory / name
            if not output.is_file():
                raise DataNotFoundError(f"Surface output not found: {output}")
            if self.verify:
                if output.stat().st_size != entry["size_bytes"]:
                    raise ValueError(f"Surface output size mismatch: {output}")
                digest = hashlib.sha256()
                with output.open("rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != entry["sha256"]:
                    raise ValueError(f"Surface output SHA256 mismatch: {output}")
        return manifest

    def read_betas(self, sub, ses, hemi, as_proxy=False):
        """Read one hemisphere as (vertices, 720), or a native nibabel proxy.

        A proxy has shape (vertices, 1, 1, 720); slice it as
        ``proxy[:, 0, 0, :]``. Invalid MGH shapes are rejected in both modes.
        """
        path = self.get_betas_path(sub, ses, hemi)
        self.read_manifest(sub, ses)
        img = nib.load(str(path))
        shape = img.shape
        if len(shape) != 4 or shape[0] <= 0 or shape[1:] != (1, 1, 720):
            raise ValueError(f"Invalid surface beta shape {shape}: {path}")
        if as_proxy:
            return img.dataobj
        return np.asanyarray(img.dataobj)[:, 0, 0, :]

    def read_trials(self, sub, ses):
        """Return 720 TSV rows as dictionaries of strings in frame order."""
        directory = self.get_session_dir_path(sub, ses)
        self.read_manifest(sub, ses)
        path = directory / "trials.tsv"
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if not reader.fieldnames or "frame_index_zero_based" not in reader.fieldnames:
                raise ValueError(f"Invalid surface trial table header: {path}")
            rows = list(reader)
        if len(rows) != 720 or any(
            row.get("frame_index_zero_based") != str(i) for i, row in enumerate(rows)
        ):
            raise ValueError(f"Invalid surface trial frame order or count: {path}")
        return rows

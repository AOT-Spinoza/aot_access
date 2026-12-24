"""The 170k grayordinate space: selecting, unfolding and writing CIFTI data.

The dataset's HCP-space files (``glmsingle/cifti``, ``localizers/cifti``) all
share one set of 170,494 *grayordinates*: the fsLR 59k cortex without its
medial wall (54,216 left + 54,225 right vertices) followed by 19 subcortical
structures as 1.6 mm voxels in MNI152NLin6Asym. Grayordinate *i* is the same
place in every subject, session and file.

:class:`Grayordinates` wraps that axis so callers never handle CIFTI
internals::

    space = Grayordinates.from_file(path)
    thalamus = betas[:, space.select("THALAMUS_LEFT")]
    left = space.to_mesh(betas, "L")            # (n_trials, 59292), NaN medial wall
    space.to_cifti(r2, "r2.dscalar.nii")        # back to a file wb_view opens

Missing data is NaN in these files and **zero is data**; nothing here masks,
fills or rescales values.
"""

from pathlib import Path

import nibabel as nib
import numpy as np

from AOTaccess.errors import DataNotFoundError

_PREFIX = "CIFTI_STRUCTURE_"
_CORTEX = {"L": "CORTEX_LEFT", "R": "CORTEX_RIGHT"}
_HEMI_ALIASES = {"L": "L", "LH": "L", "LEFT": "L", "R": "R", "RH": "R", "RIGHT": "R"}


def normalize_hemi(hemi):
    """``'L'``/``'R'`` from any usual spelling (``'lh'``, ``'left'``, ``'L'``)."""
    key = _HEMI_ALIASES.get(str(hemi).upper())
    if key is None:
        raise ValueError(f"hemi must be 'L' or 'R' (or 'lh'/'rh'), got {hemi!r}")
    return key


def as_mask(mask):
    """``mask`` as a boolean array. NaN is refused, because it would count as selected."""
    mask = np.asarray(mask)
    if mask.dtype.kind == "f" and np.isnan(mask).any():
        raise ValueError("mask contains NaN; compare it with a threshold first (mask > 0)")
    return mask.astype(bool)


class Grayordinates:
    """The location axis of a CIFTI file (a ``BrainModelAxis`` made friendly)."""

    def __init__(self, axis):
        """
        Parameters:
            axis (nibabel.cifti2.BrainModelAxis): the file's location axis.
        """
        self.axis = axis
        self._structures = {}
        for name, slc, _ in axis.iter_structures():
            start, stop, _ = slc.indices(len(axis))
            self._structures[str(name)[len(_PREFIX):]] = slice(start, stop)

    @classmethod
    def from_file(cls, path):
        """The location axis of a ``.dscalar`` / ``.dtseries`` / ``.dlabel`` file."""
        path = Path(path)
        if not path.exists():
            raise DataNotFoundError(f"CIFTI file not found: {path}")
        return cls(nib.load(path).header.get_axis(1))

    def __len__(self):
        return len(self.axis)

    def __eq__(self, other):
        """True when both describe the same locations in the same order."""
        return isinstance(other, Grayordinates) and self.axis == other.axis

    __hash__ = None

    # ------------------------------------------------------------------
    # selecting
    # ------------------------------------------------------------------
    @property
    def structures(self):
        """Structure names in file order, e.g. ``'CORTEX_LEFT'``, ``'THALAMUS_LEFT'``."""
        return list(self._structures)

    def select(self, structure=None, hemi=None):
        """Boolean mask over grayordinates.

        Parameters:
            structure (str | list[str] | None): A structure name (with or
                without the ``CIFTI_STRUCTURE_`` prefix, any case), the groups
                ``"cortex"`` / ``"subcortex"``, or a list of these (union).
                ``None`` selects everything.
            hemi (str | None): ``"L"`` or ``"R"`` keeps only structures of that
                side; midline structures (``BRAIN_STEM``) are dropped.
        """
        names = self._names(structure)
        if hemi is not None:
            side = "_LEFT" if normalize_hemi(hemi) == "L" else "_RIGHT"
            names = [n for n in names if n.endswith(side)]
            if not names:
                raise ValueError(f"No structure in {structure!r} lies in hemisphere {hemi!r}")
        out = np.zeros(len(self), dtype=bool)
        for name in names:
            out[self._structures[name]] = True
        return out

    def _names(self, structure):
        if structure is None:
            return self.structures
        if not isinstance(structure, str):
            requested = {n for s in structure for n in self._names(s)}
            if not requested:
                raise ValueError("structure list is empty")
            return [n for n in self.structures if n in requested]
        key = structure.upper()
        if key.startswith(_PREFIX):
            key = key[len(_PREFIX):]
        cortex = [n for n in self.structures if n in _CORTEX.values()]
        if key == "CORTEX":
            return cortex
        if key == "SUBCORTEX":
            return [n for n in self.structures if n not in cortex]
        if key not in self._structures:
            raise ValueError(
                f"Unknown structure {structure!r}. Use 'cortex', 'subcortex' or one of "
                f"{self.structures}"
            )
        return [key]

    # ------------------------------------------------------------------
    # unfolding cortex to a full mesh
    # ------------------------------------------------------------------
    def n_vertices(self, hemi):
        """Vertices of the full mesh of one hemisphere, medial wall included."""
        return int(self.axis.nvertices[_PREFIX + _CORTEX[normalize_hemi(hemi)]])

    def vertices(self, hemi):
        """Mesh vertex index of every cortical grayordinate of one hemisphere."""
        return np.asarray(self.axis.vertex[self._structures[_CORTEX[normalize_hemi(hemi)]]])

    def to_mesh(self, values, hemi):
        """Cortical values of one hemisphere on the full surface mesh.

        ``values`` has the grayordinates on its **last** axis. The medial wall,
        which the CIFTI files leave out, comes back as NaN, so the result can be
        plotted on any fsLR 59k surface (or pycortex ``hcp_999999_avg``).
        """
        values = self._check_last_axis(values)
        dtype = np.result_type(values.dtype, np.float32)
        out = np.full(values.shape[:-1] + (self.n_vertices(hemi),), np.nan, dtype=dtype)
        out[..., self.vertices(hemi)] = values[
            ..., self._structures[_CORTEX[normalize_hemi(hemi)]]
        ]
        return out

    # ------------------------------------------------------------------
    # writing
    # ------------------------------------------------------------------
    def to_cifti(self, values, output_path=None, names=None, mask=None):
        """Values per grayordinate as a dense-scalar CIFTI image.

        Parameters:
            values (array): ``(n,)`` or ``(n_maps, n)``.
            output_path (Path | str): Written when given; end it in
                ``.dscalar.nii`` so Connectome Workbench recognises it.
            names (list[str]): One name per map (default ``map-0``, ...).
            mask (bool array): The selection ``values`` were taken from (as
                returned by :meth:`select`); other grayordinates become NaN.

        Returns:
            nibabel.Cifti2Image
        """
        values = np.asarray(values)
        if values.ndim not in (1, 2):
            raise ValueError(f"values must be 1-D or (maps, locations), got shape {values.shape}")
        values = np.atleast_2d(values).astype(np.float32)
        if mask is not None:
            mask = as_mask(mask)
            if mask.shape != (len(self),) or values.shape[1] != int(mask.sum()):
                raise ValueError(
                    f"values {values.shape} do not fit a mask of shape {mask.shape} "
                    f"with {int(mask.sum())} selected of {len(self)} grayordinates"
                )
            full = np.full((values.shape[0], len(self)), np.nan, dtype=np.float32)
            full[:, mask] = values
            values = full
        self._check_last_axis(values)
        if names is None:
            names = [f"map-{i}" for i in range(values.shape[0])]
        elif isinstance(names, str):
            names = [names]
        if len(names) != values.shape[0]:
            raise ValueError(f"{len(names)} names for {values.shape[0]} maps")
        img = nib.Cifti2Image(values, (nib.cifti2.ScalarAxis(list(names)), self.axis))
        img.nifti_header.set_intent("NIFTI_INTENT_CONNECTIVITY_DENSE_SCALARS")
        if output_path is not None:
            nib.save(img, str(output_path))
        return img

    def _check_last_axis(self, values):
        values = np.asarray(values)
        if values.ndim == 0 or values.shape[-1] != len(self):
            raise ValueError(
                f"Expected {len(self)} grayordinates on the last axis, got shape {values.shape}"
            )
        return values

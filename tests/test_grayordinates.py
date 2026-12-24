"""Grayordinates: selection, unfolding and writing, on a tiny synthetic axis."""

import nibabel as nib
import numpy as np
import pytest

from AOTaccess.errors import DataNotFoundError
from AOTaccess.grayordinates import Grayordinates, normalize_hemi


@pytest.fixture
def space(tiny_brain_axis):
    return Grayordinates(tiny_brain_axis)


def test_structures_in_file_order(space):
    assert space.structures == [
        "CORTEX_LEFT", "CORTEX_RIGHT", "BRAIN_STEM", "THALAMUS_LEFT", "THALAMUS_RIGHT"]
    assert len(space) == 13


@pytest.mark.parametrize("name", ["THALAMUS_LEFT", "thalamus_left", "CIFTI_STRUCTURE_THALAMUS_LEFT"])
def test_select_one_structure_any_spelling(space, name):
    assert np.flatnonzero(space.select(name)).tolist() == [9, 10]


def test_select_groups_partition_the_axis(space):
    cortex, sub = space.select("cortex"), space.select("subcortex")
    assert cortex.sum() == 7 and sub.sum() == 6 and not (cortex & sub).any()
    assert space.select().all()
    union = space.select(["cortex", "THALAMUS_RIGHT"])
    assert union.sum() == 9


def test_select_hemi_drops_midline(space):
    left = space.select(hemi="lh")
    assert np.flatnonzero(left).tolist() == [0, 1, 2, 9, 10]
    with pytest.raises(ValueError, match="hemisphere"):
        space.select("BRAIN_STEM", hemi="L")


def test_select_unknown_names_the_choices(space):
    with pytest.raises(ValueError, match="THALAMUS_LEFT"):
        space.select("PINEAL")
    with pytest.raises(ValueError, match="empty"):
        space.select([])


def test_to_mesh_puts_values_at_their_vertices(space):
    data = np.arange(26, dtype=np.float32).reshape(2, 13)
    left = space.to_mesh(data, "L")
    assert left.shape == (2, 5) and space.n_vertices("L") == 5
    np.testing.assert_array_equal(left[1, [0, 2, 4]], data[1, :3])
    assert np.isnan(left[:, [1, 3]]).all()
    assert space.to_mesh(np.arange(13), "R").dtype.kind == "f"


def test_cifti_round_trip_keeps_nan_and_zero(space, tmp_path):
    data = np.arange(13, dtype=np.float32)
    data[0], data[1] = 0.0, np.nan
    path = tmp_path / "x.dscalar.nii"
    space.to_cifti(data, path, names="r2")
    img = nib.load(path)
    np.testing.assert_array_equal(np.asarray(img.dataobj)[0], data)
    assert list(img.header.get_axis(0).name) == ["r2"]
    assert Grayordinates.from_file(path) == space


def test_cifti_from_a_selection_fills_nan(space):
    mask = space.select("THALAMUS_LEFT")
    out = np.asarray(space.to_cifti(np.ones((3, 2)), mask=mask).dataobj)
    assert out.shape == (3, 13) and np.isnan(out[:, ~mask]).all() and (out[:, mask] == 1).all()
    with pytest.raises(ValueError, match="do not fit"):
        space.to_cifti(np.ones((3, 4)), mask=mask)


def test_wrong_lengths_and_missing_file(space, tmp_path):
    with pytest.raises(ValueError, match="13 grayordinates"):
        space.to_mesh(np.zeros(12), "L")
    with pytest.raises(ValueError, match="names"):
        space.to_cifti(np.zeros((2, 13)), names=["one"])
    with pytest.raises(DataNotFoundError):
        Grayordinates.from_file(tmp_path / "none.dscalar.nii")


def test_normalize_hemi():
    assert [normalize_hemi(h) for h in ("L", "lh", "left", "R", "RH")] == ["L", "L", "L", "R", "R"]
    with pytest.raises(ValueError):
        normalize_hemi("both")

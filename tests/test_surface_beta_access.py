"""Tests for SurfaceBetaAccess — the fsnative main-task betas."""

import hashlib
import json

import nibabel as nib
import numpy as np
import pytest

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.surface_beta_access import SurfaceBetaAccess


def _record(path):
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def _update_manifest(directory):
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["outputs"] = {
        name: _record(directory / name)
        for name in ("lh.betas.mgh", "rh.betas.mgh", "trials.tsv")
    }
    path.write_text(json.dumps(manifest))


STORE = "derivatives/glmsingle/surface/fsnative_res-1p25mm_projfrac-avg-0-1-0p1_trilinear_v1"


@pytest.fixture
def store(tmp_path):
    """A dataset root with one session; returns (root, session directory)."""
    directory = tmp_path / STORE / "sub-003" / "ses-01"
    directory.mkdir(parents=True)
    arr = np.arange(3 * 720, dtype=np.float32).reshape(3, 1, 1, 720)
    arr[0, 0, 0, 0] = np.nan
    arr[1, 0, 0, 0] = 0
    for hemi, sign in (("lh", 1), ("rh", -1)):
        nib.save(nib.MGHImage(sign * arr, np.eye(4)), str(directory / f"{hemi}.betas.mgh"))
    (directory / "trials.tsv").write_text(
        "frame_index_zero_based\trun\tmovie_file\n"
        + "".join(f"{i}\t1\t0001_fw.mp4\n" for i in range(720))
    )
    (directory / "manifest.json").write_text(json.dumps({
        "identity": {"subject": "sub-003", "session": "ses-01"}, "outputs": {}
    }))
    _update_manifest(directory)
    return tmp_path, directory


def test_arrays_proxy_and_trials(store):
    root, _ = store
    reader = SurfaceBetaAccess(root)
    for hemi in ("lh", "rh"):
        data = reader.read_betas(3, 1, hemi)
        proxy = reader.read_betas("sub-003", "ses-01", hemi, as_proxy=True)
        assert data.shape == (3, 720)
        assert proxy.shape == (3, 1, 1, 720)
        assert np.isnan(data[0, 0]) and data[1, 0] == 0
        np.testing.assert_equal(data, np.asarray(proxy)[:, 0, 0, :])
    rows = reader.read_trials(3, 1)
    assert len(rows) == 720 and rows[0]["movie_file"] == "0001_fw.mp4"
    assert rows[-1]["frame_index_zero_based"] == "719"


def test_hemisphere_spellings(store):
    root, _ = store
    reader = SurfaceBetaAccess(root)
    for left, right in (("L", "R"), ("lh", "rh")):
        assert reader.get_betas_path(3, 1, left).name == "lh.betas.mgh"
        assert reader.read_betas(3, 1, left)[2, 5] == 2 * 720 + 5
        assert reader.read_betas(3, 1, right)[2, 5] == -(2 * 720 + 5)
    assert reader.n_vertices(3, "L") == reader.n_vertices("sub-003", "rh") == 3
    with pytest.raises(ValueError, match="hemi"):
        reader.read_betas(3, 1, "both")


def test_selected_trials_and_vertices(store):
    root, _ = store
    reader = SurfaceBetaAccess(root)
    whole = reader.read_betas(3, 1, "L")
    assert whole.dtype == np.float32 and whole.dtype.isnative
    keep = np.array([False, True, True])
    np.testing.assert_array_equal(reader.read_betas(3, 1, "L", trials=[700, 2]), whole[:, [700, 2]])
    np.testing.assert_array_equal(reader.read_betas(3, 1, "L", vertices=keep), whole[keep])
    np.testing.assert_array_equal(
        reader.read_betas(3, 1, "L", trials=[700, 2], vertices=keep), whole[keep][:, [700, 2]]
    )
    with pytest.raises(ValueError, match="proxy"):
        reader.read_betas(3, 1, "L", as_proxy=True, trials=[0])


def test_root_dir_is_a_dataset_root_but_the_store_itself_works(store):
    root, directory = store
    by_root = SurfaceBetaAccess(root_dir=root)
    by_config = SurfaceBetaAccess(config=Config(root_dir=root))
    by_store = SurfaceBetaAccess(root_dir=root / STORE)
    for reader in (by_root, by_config, by_store):
        assert reader.get_session_dir_path(3, 1) == directory
    # neither: the error names where the store belongs in a dataset
    empty = root / "elsewhere"
    empty.mkdir()
    with pytest.raises(DataNotFoundError, match=STORE):
        SurfaceBetaAccess(root_dir=empty).read_betas(3, 1, "L")


def test_checksums_are_opt_in_and_cover_only_the_file_read(store):
    root, directory = store
    path = directory / "trials.tsv"
    data = path.read_bytes()
    path.write_bytes(data.replace(b"0001_fw", b"0002_fw"))
    assert SurfaceBetaAccess(root).read_trials(3, 1)[0]["movie_file"] == "0002_fw.mp4"
    checked = SurfaceBetaAccess(root, verify=True)
    with pytest.raises(ValueError, match="SHA256.*trials.tsv"):
        checked.read_trials(3, 1)
    checked.read_betas(3, 1, "lh")
    path.write_bytes(data + b"x")
    with pytest.raises(ValueError, match="size.*trials.tsv"):
        checked.read_trials(3, 1)

    betas = directory / "rh.betas.mgh"
    raw = bytearray(betas.read_bytes())
    raw[400] ^= 1
    betas.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA256.*rh.betas.mgh"):
        checked.read_betas(3, 1, "rh")
    checked.read_betas(3, 1, "lh")


def test_missing_incomplete_and_identity(store):
    root, directory = store
    reader = SurfaceBetaAccess(root)
    with pytest.raises(ValueError, match="identifier"):
        reader.get_session_dir_path("../x", 1)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["identity"]["subject"] = "sub-004"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        reader.read_betas(3, 1, "lh")
    manifest["identity"]["subject"] = "sub-003"
    del manifest["outputs"]["rh.betas.mgh"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incomplete"):
        reader.read_manifest(3, 1)
    _update_manifest(directory)
    (directory / "rh.betas.mgh").unlink()
    with pytest.raises(DataNotFoundError, match="rh.betas.mgh"):
        reader.read_betas(3, 1, "rh")
    reader.read_betas(3, 1, "lh")                              # does not need the other one
    manifest_path.unlink()
    with pytest.raises(DataNotFoundError, match="manifest.json"):
        reader.read_betas(3, 1, "lh")


def test_shape_and_trial_order_rejected(store):
    root, directory = store
    nib.save(
        nib.MGHImage(np.zeros((3, 1, 1, 719), np.float32), np.eye(4)),
        str(directory / "lh.betas.mgh"),
    )
    _update_manifest(directory)
    for as_proxy in (True, False):
        with pytest.raises(ValueError, match="shape"):
            SurfaceBetaAccess(root).read_betas(3, 1, "lh", as_proxy=as_proxy)
    path = directory / "trials.tsv"
    text = path.read_text()
    path.write_text(text.replace("0\t1\t", "2\t1\t", 1))
    _update_manifest(directory)
    with pytest.raises(ValueError, match="frame order"):
        SurfaceBetaAccess(root).read_trials(3, 1)
    path.write_text(text[: text.rindex("719\t")])
    _update_manifest(directory)
    with pytest.raises(ValueError, match="719"):
        SurfaceBetaAccess(root).read_trials(3, 1)


@pytest.mark.cluster
def test_real_session_with_checksums(aot_config):
    reader = SurfaceBetaAccess(config=aot_config, verify=True)
    path = reader.get_betas_path(5, 3, "R")
    truth = nib.load(path).get_fdata(dtype=np.float32)[:, 0, 0, :]
    np.testing.assert_array_equal(reader.read_betas(5, 3, "R", trials=[8, 719]), truth[:, [8, 719]])
    assert reader.n_vertices(5, "R") == len(truth)
    assert len(reader.read_trials(5, 3)) == 720

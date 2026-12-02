"""Synthetic tests for the standalone read-only surface accessor."""

import hashlib
import json

import nibabel as nib
import numpy as np
import pytest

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


@pytest.fixture
def store(tmp_path):
    directory = tmp_path / "sub-003" / "ses-01"
    directory.mkdir(parents=True)
    arr = np.ones((3, 1, 1, 720), dtype=np.float32)
    arr[0, 0, 0, 0] = np.nan
    arr[1, 0, 0, 0] = 0
    for hemi in ("lh", "rh"):
        nib.save(nib.MGHImage(arr, np.eye(4)), str(directory / f"{hemi}.betas.mgh"))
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


def test_integrity_is_default_and_opt_out(store):
    root, directory = store
    path = directory / "trials.tsv"
    data = path.read_bytes()
    path.write_bytes(data.replace(b"0001_fw", b"0002_fw"))
    with pytest.raises(ValueError, match="SHA256"):
        SurfaceBetaAccess(root).read_betas(3, 1, "lh")
    assert SurfaceBetaAccess(root, verify=False).read_trials(3, 1)[0]["movie_file"] == "0002_fw.mp4"
    path.write_bytes(data + b"x")
    with pytest.raises(ValueError, match="size"):
        SurfaceBetaAccess(root).read_manifest(3, 1)


def test_missing_incomplete_identity_and_hemi(store):
    root, directory = store
    reader = SurfaceBetaAccess(root, verify=False)
    with pytest.raises(ValueError, match="hemi"):
        reader.read_betas(3, 1, "left")
    with pytest.raises(ValueError, match="identifier"):
        reader.get_session_dir_path("../x", 1)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["identity"]["subject"] = "sub-004"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        reader.read_manifest(3, 1)
    manifest["identity"]["subject"] = "sub-003"
    del manifest["outputs"]["rh.betas.mgh"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incomplete"):
        reader.read_manifest(3, 1)
    _update_manifest(directory)
    (directory / "rh.betas.mgh").unlink()
    with pytest.raises(DataNotFoundError):
        reader.read_manifest(3, 1)


def test_shape_and_trial_order_rejected(store):
    root, directory = store
    nib.save(nib.MGHImage(np.zeros((3, 1, 1, 719), np.float32), np.eye(4)), str(directory / "lh.betas.mgh"))
    _update_manifest(directory)
    for as_proxy in (True, False):
        with pytest.raises(ValueError, match="shape"):
            SurfaceBetaAccess(root).read_betas(3, 1, "lh", as_proxy=as_proxy)
    path = directory / "trials.tsv"
    path.write_text(path.read_text().replace("0\t1\t", "2\t1\t", 1))
    _update_manifest(directory)
    with pytest.raises(ValueError, match="frame order"):
        SurfaceBetaAccess(root).read_trials(3, 1)

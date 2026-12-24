"""Tests for CiftiAccess — the 170k main-task betas."""

import tracemalloc

import nibabel as nib
import numpy as np
import pytest

from AOTaccess.cifti_access import CiftiAccess, take_betas
from AOTaccess.errors import DataNotFoundError

N_TRIALS = 6


def _write_session(root, axis, ses, betas):
    func = root / f"derivatives/glmsingle/cifti/sub-001/ses-{ses:02d}/func"
    func.mkdir(parents=True)
    stem = f"sub-001_ses-{ses:02d}_task-AOT"
    names = nib.cifti2.ScalarAxis([f"t{i}" for i in range(len(betas))])
    nib.save(
        nib.Cifti2Image(betas.astype(np.float32), (names, axis)),
        str(func / f"{stem}_space-fsLR_den-170k_desc-betas_bold.dscalar.nii"),
    )
    (func / f"{stem}_desc-betas_trials.tsv").write_text(
        "frame_index_zero_based\trun\tmovie_file\n"
        + "".join(f"{i}\t1\t{i:04d}_fw.mp4\n" for i in range(len(betas)))
    )


@pytest.fixture
def store(tmp_path, tiny_brain_axis):
    betas = np.random.default_rng(0).normal(size=(N_TRIALS, len(tiny_brain_axis)))
    betas[:, 2] = np.nan
    betas[1, 0] = 0
    _write_session(tmp_path, tiny_brain_axis, 1, betas)
    return tmp_path, betas.astype(np.float32)


def test_reads_everything_or_the_requested_part(store):
    root, betas = store
    cifti = CiftiAccess(root_dir=root)
    whole = cifti.read_betas(1, 1)
    assert whole.dtype == np.float32 and type(whole) is np.ndarray
    np.testing.assert_array_equal(whole, betas)               # NaN and 0 as stored

    where = cifti.grayordinates(1).select("THALAMUS_RIGHT")
    np.testing.assert_array_equal(cifti.read_betas(1, 1, trials=[4, 1]), betas[[4, 1]])
    np.testing.assert_array_equal(cifti.read_betas("sub-001", 1, locations=where), betas[:, where])
    part = cifti.read_betas(1, 1, trials=[4, 1], locations=where)
    np.testing.assert_array_equal(part, betas[[4, 1]][:, where])
    assert part.dtype == np.float32


def test_reads_are_copies(store):
    """Changing what came out must not change the next read."""
    root, betas = store
    cifti = CiftiAccess(root_dir=root)
    cifti.read_betas(1, 1)[:] = 7
    np.testing.assert_array_equal(cifti.read_betas(1, 1), betas)


def test_trial_and_location_selections_are_checked():
    betas = np.arange(12.0).reshape(4, 3)
    # beta_index arrives as float because blanks are missing in that column
    np.testing.assert_array_equal(take_betas(betas, trials=np.array([2.0, 0.0])), betas[[2, 0]])
    np.testing.assert_array_equal(
        take_betas(betas, trials=np.array([True, False, False, True])), betas[[0, 3]]
    )
    np.testing.assert_array_equal(take_betas(betas, trials=3), betas[[3]])
    for bad in ([-1], [4], [0.5], [np.nan], [True, False]):
        with pytest.raises(ValueError, match="rials must"):
            take_betas(betas, trials=bad)
    for bad in ([0, 1, 2], [True, False]):
        with pytest.raises(ValueError, match="locations must"):
            take_betas(betas, locations=bad)


def test_grayordinates_are_cached_and_checked(store, tiny_brain_axis):
    root, betas = store
    cifti = CiftiAccess(root_dir=root)
    assert cifti.grayordinates(1) is cifti.grayordinates(1)
    assert len(cifti.grayordinates(1)) == 13
    _write_session(root, tiny_brain_axis[:12], 2, betas[:, :12])
    with pytest.raises(ValueError, match="ses-02.*differ"):
        cifti.read_betas(1, 2)


def test_trial_table(store):
    root, _ = store
    cifti = CiftiAccess(root_dir=root)
    rows = cifti.read_trials(1, 1)
    assert len(rows) == N_TRIALS and rows[3]["movie_file"] == "0003_fw.mp4"
    path = cifti.get_trials_path(1, 1)
    path.write_text(path.read_text().replace("\n2\t", "\n5\t"))
    with pytest.raises(ValueError, match="frame order"):
        cifti.read_trials(1, 1)


def test_missing_files_name_the_path(tmp_path):
    cifti = CiftiAccess(root_dir=tmp_path)
    with pytest.raises(DataNotFoundError, match="sub-001_ses-03_task-AOT_space-fsLR_den-170k"):
        cifti.read_betas(1, 3)
    with pytest.raises(DataNotFoundError, match="sub-001_ses-03_task-AOT_desc-betas_trials.tsv"):
        cifti.read_trials(1, 3)
    with pytest.raises(DataNotFoundError, match="sub-001"):
        cifti.grayordinates(1)


@pytest.mark.cluster
def test_real_values_and_memory(aot_config):
    cifti = CiftiAccess(config=aot_config)
    truth = nib.load(cifti.get_betas_path(4, 7)).get_fdata(dtype=np.float32)
    assert truth.shape == (720, 170494)
    where = cifti.grayordinates(4).select("HIPPOCAMPUS_LEFT")
    cifti.read_betas(4, 7, trials=[0])                        # header is parsed now

    tracemalloc.start()
    two = cifti.read_betas(4, 7, trials=[719, 3])
    structure = cifti.read_betas(4, 7, locations=where)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_array_equal(two, truth[[719, 3]])
    np.testing.assert_array_equal(structure, truth[:, where])
    assert np.isfinite(structure).all()
    assert peak < 20e6                                        # the file is 492 MB


@pytest.mark.cluster
def test_real_trial_tables_match_the_events(aot_config):
    from AOTaccess.subject import AOTSubject

    sub = AOTSubject(4, config=aot_config)
    rows = sub.cifti.read_trials(4, 7)
    t = sub.trial_info(ses=7)
    t = t[~t.is_blank]
    assert t.beta_index.tolist() == list(range(720))
    assert [f"{int(v):04d}_{d}.mp4" for v, d in zip(t.video, t.direction)] == [
        r["movie_file"].split("/")[-1] for r in rows
    ]
    assert t.run.tolist() == [int(r["run"]) for r in rows]

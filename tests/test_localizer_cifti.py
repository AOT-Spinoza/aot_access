"""Tests for single trials and time courses of the localizers (LocalizerAccess).

The synthetic store holds one localizer with trials ('demo': two conditions of
two trials each, interleaved with another task) and one without ('prf').
"""

import json
import tracemalloc

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml
from nibabel.cifti2 import ScalarAxis, SeriesAxis

from AOTaccess.errors import DataNotFoundError
from AOTaccess.grayordinates import Grayordinates
from AOTaccess.localizer_access import LocalizerAccess

SUBJECTS = range(1, 9)
TRIAL_LOCALIZERS = ("floc", "time")

# session order: b a a b; the other trials of the session belong to another task
SESSION_TRIAL = [0, 1, 5, 7]
CATEGORY = ["b", "a", "a", "b"]
SERIES_VOLUME = [0, 0, 1, 1]
GRID = (2, 3, 2)


def _save_cifti(path, rows, axis, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Cifti2Image(np.asarray(data, dtype=np.float32), (rows, axis)), str(path))


def _volume_trials():
    """(4 trials, x, y, z), a different value everywhere, 0 in one 'unanalysed' voxel."""
    data = np.arange(4 * 12, dtype=np.float32).reshape((4,) + GRID) + 1
    data[:, 0, 0, 0] = 0
    return data


@pytest.fixture
def store(tmp_path, tiny_brain_axis):
    """Dataset root with the two synthetic localizers and their CIFTI files."""
    localizers = tmp_path / "derivatives" / "localizers"
    demo = {
        "localizer": "demo",
        "kind": "contrast",
        "session": "ses-X",
        "task": "Demo",
        "defaults": {"space": "T1w", "resolution": "2p0mm"},
        "maps": {
            "aVsBaseline": {"template": "statmap"},
            "a": {"template": "betaseries", "kind": "betaseries"},
            "b": {"template": "betaseries", "kind": "betaseries"},
        },
        "path_templates": {
            "trials": {"template": "sub-{sub}/design/trials.tsv", "parameters": ["sub"]},
            "betaseries": {
                "template": "sub-{sub}/{space}/{resolution}/{map}.nii.gz",
                "parameters": ["sub", "map", "space", "resolution"],
            },
            "reliability_sidecar": {
                "template": "sub-{sub}/{space}/{resolution}/map.json",
                "parameters": ["sub", "space", "resolution"],
            },
        },
    }
    prf = {"localizer": "prf", "session": "ses-pRF", "maps": {}, "path_templates": {}}
    for manifest in (demo, prf):
        folder = localizers / manifest["localizer"]
        folder.mkdir(parents=True)
        (folder / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))

    sub = localizers / "demo" / "sub-001"
    (sub / "design").mkdir(parents=True)
    pd.DataFrame(
        {"session_trial": SESSION_TRIAL, "category": CATEGORY, "series_volume": SERIES_VOLUME}
    ).to_csv(sub / "design" / "trials.tsv", sep="\t", index=False)
    volumes = sub / "T1w" / "2p0mm"
    volumes.mkdir(parents=True)
    trials = _volume_trials()
    for name, rows in (("a", [1, 2]), ("b", [0, 3])):
        image = nib.Nifti1Image(np.moveaxis(trials[rows], 0, -1), np.eye(4))
        nib.save(image, str(volumes / f"{name}.nii.gz"))
    (volumes / "map.json").write_text(json.dumps({
        "curve_split_half_null": "labels shuffled",
        "curve_split_half_null_mean": 0.01,
        "curve_split_half_null_p50": 0.02,
        "curve_split_half_null_p95": 0.37,
        "curve_split_half_null_p99": 0.48,
    }))

    betas = np.arange(4 * 13, dtype=np.float32).reshape(4, 13)
    func = localizers / "cifti" / "sub-001" / "ses-X" / "func"
    stem = "sub-001_ses-X_task-Demo_space-fsLR_den-170k_desc-"
    names = [f"trial-{t:03d}_{c}" for t, c in zip(SESSION_TRIAL, CATEGORY)]
    _save_cifti(func / f"{stem}betas_bold.dscalar.nii", ScalarAxis(names), tiny_brain_axis, betas)
    _save_cifti(
        func / f"{stem}conditionmeans_bold.dscalar.nii", ScalarAxis(["a", "b"]), tiny_brain_axis,
        [betas[[1, 2]].mean(axis=0), betas[[0, 3]].mean(axis=0)],
    )

    func = localizers / "cifti" / "sub-001" / "ses-pRF" / "func"
    stem = "sub-001_ses-pRF_task-pRF_rec-nordicstc_"
    time = SeriesAxis(start=0, step=0.9, size=5)
    for part, desc, offset in (("run-02_", "psc", 100), ("", "medianpsc", 200)):
        _save_cifti(
            func / f"{stem}{part}space-fsLR_den-170k_desc-{desc}_bold.dtseries.nii", time,
            tiny_brain_axis, np.arange(5 * 13).reshape(5, 13) + offset,
        )
    return tmp_path


@pytest.fixture
def loc(store):
    return LocalizerAccess(root_dir=store)


# ----------------------------------------------------------------------
# synthetic store
# ----------------------------------------------------------------------
def test_cifti_folder_is_not_a_localizer(loc):
    assert loc.localizers() == ["demo", "prf"]


def test_read_trials_adds_the_cifti_map_index(loc):
    trials = loc.read_trials("demo", 1)
    assert list(trials.columns) == ["map_index", "session_trial", "category", "series_volume"]
    assert list(trials["map_index"]) == [0, 1, 2, 3]
    assert list(trials["session_trial"]) == SESSION_TRIAL


def test_conditions_follow_the_manifest(loc):
    assert loc.conditions("demo") == ["a", "b"]
    assert loc.conditions("prf") == []


def test_prf_has_no_trials_and_demo_no_timeseries(loc):
    for call in (loc.read_trials, loc.read_betas):
        with pytest.raises(ValueError, match="read_timeseries"):
            call("prf", 1)
    with pytest.raises(ValueError, match="read_betas"):
        loc.read_timeseries("demo", 1)


def test_fslr_betas_whole_and_selected(loc):
    everything = loc.read_betas("demo", 1)
    np.testing.assert_array_equal(everything, np.arange(52).reshape(4, 13))
    assert everything.dtype == np.float32
    left = loc.read_betas("demo", 1, structure="cortex", hemi="L")
    np.testing.assert_array_equal(left, everything[:, :3])
    right_thalamus = loc.read_betas("demo", 1, structure="THALAMUS_RIGHT")
    np.testing.assert_array_equal(right_thalamus, everything[:, 11:])


def test_fslr_result_is_a_writable_copy(loc):
    first = loc.read_betas("demo", 1)
    first[:] = -1
    assert loc.read_betas("demo", 1).min() == 0


def test_fslr_means_have_condition_rows(loc):
    betas = loc.read_betas("demo", 1)
    means = loc.read_betas("demo", 1, mean=True)
    np.testing.assert_array_equal(means, [betas[[1, 2]].mean(0), betas[[0, 3]].mean(0)])


def test_t1w_betas_are_in_session_order(loc):
    betas = loc.read_betas("demo", 1, space="T1w")
    np.testing.assert_array_equal(betas, _volume_trials())
    assert betas.dtype == np.float32
    means = loc.read_betas("demo", 1, space="T1w", mean=True)
    np.testing.assert_array_equal(means, [betas[[1, 2]].mean(0), betas[[0, 3]].mean(0)])


@pytest.mark.parametrize("kwargs, message", [
    ({"space": "fsnative"}, "fsLR"),
    ({"space": "T1w", "hemi": "L"}, "fsLR"),
    ({"space": "T1w", "structure": "cortex"}, "fsLR"),
    ({"space": "fsLR", "resolution": "2p0mm"}, "T1w"),
])
def test_keywords_that_do_not_fit_the_space(loc, kwargs, message):
    with pytest.raises(ValueError, match=message):
        loc.read_betas("demo", 1, **kwargs)


def test_maps_that_do_not_match_the_trial_table_are_refused(loc, store, tiny_brain_axis):
    path = loc.cifti_path("demo", 1, "betas")
    _save_cifti(
        path, ScalarAxis([f"trial-{t:03d}_x" for t in (0, 1, 7, 5)]), tiny_brain_axis,
        np.zeros((4, 13)),
    )
    with pytest.raises(ValueError, match="do not match the trial table"):
        loc.read_betas("demo", 1)
    path = loc.cifti_path("demo", 1, "conditionmeans")
    _save_cifti(path, ScalarAxis(["b", "a"]), tiny_brain_axis, np.zeros((2, 13)))
    with pytest.raises(ValueError, match="do not match the conditions"):
        loc.read_betas("demo", 1, mean=True)


def test_timeseries_run_and_median(loc):
    data, seconds = loc.read_timeseries("prf", 1, run=2)
    np.testing.assert_array_equal(data, np.arange(65).reshape(5, 13) + 100)
    np.testing.assert_allclose(seconds, [0, 0.9, 1.8, 2.7, 3.6])
    median, _ = loc.read_timeseries("prf", 1)
    np.testing.assert_array_equal(median, data + 100)
    stem, _ = loc.read_timeseries("prf", 1, structure="BRAIN_STEM")
    np.testing.assert_array_equal(stem, median[:, 7:9])


def test_missing_files_name_the_path(loc):
    with pytest.raises(DataNotFoundError, match="run-03_space-fsLR"):
        loc.read_timeseries("prf", 1, run=3)
    with pytest.raises(DataNotFoundError, match="sub-002/design/trials.tsv"):
        loc.read_betas("demo", 2)


def test_cifti_path_needs_a_run_only_for_single_runs(loc):
    for run in (2, "2", "run-02", 2.0):
        assert loc.cifti_path("prf", 1, "psc", run=run).name.startswith(
            "sub-001_ses-pRF_task-pRF_rec-nordicstc_run-02_"
        )
    with pytest.raises(ValueError, match="run number"):
        loc.cifti_path("prf", 1, "psc")
    with pytest.raises(ValueError, match="run number"):
        loc.cifti_path("demo", 1, "betas", run=1)
    with pytest.raises(ValueError, match="desc"):
        loc.cifti_path("demo", 1, "zscore")


def test_reliability_null(loc):
    assert loc.reliability_null("demo", 1) == {
        "mean": 0.01, "p50": 0.02, "p95": 0.37, "p99": 0.48
    }
    with pytest.raises(DataNotFoundError, match="1p25mm"):
        loc.reliability_null("demo", 1, resolution="1p25mm")
    with pytest.raises(ValueError, match="no reliability map"):
        loc.reliability_null("prf", 1)


# ----------------------------------------------------------------------
# real data
# ----------------------------------------------------------------------
@pytest.fixture
def real(aot_config):
    return LocalizerAccess(config=aot_config)


def _condition_column(trials):
    return trials["category"] if "category" in trials else trials["label"]


def _correlation_by_lag(a, b, lags=(-2, -1, 0, 1, 2)):
    """Correlation over rows (median over columns) of ``a`` against ``b`` moved by each lag."""
    out = []
    for lag in lags:
        x = a[max(0, lag): len(a) + min(0, lag)]
        y = b[max(0, -lag): len(b) - max(0, lag)]
        x, y = (v - v.mean(axis=0) for v in (x, y))
        out.append(np.median((x * y).sum(axis=0) / np.sqrt((x**2).sum(axis=0) * (y**2).sum(axis=0))))
    return dict(zip(lags, out))


@pytest.mark.cluster
@pytest.mark.parametrize("localizer", TRIAL_LOCALIZERS)
def test_real_volume_and_cifti_trial_tables_agree(real, localizer):
    """Including map_index, which read_trials derives from the row number."""
    for sub in SUBJECTS:
        path = real.cifti_path(localizer, sub, "betas")
        table = path.name.replace("space-fsLR_den-170k_", "").replace(
            "_bold.dscalar.nii", "_trials.tsv"
        )
        pd.testing.assert_frame_equal(
            real.read_trials(localizer, sub), pd.read_csv(path.with_name(table), sep="\t")
        )


@pytest.mark.cluster
@pytest.mark.parametrize("localizer", TRIAL_LOCALIZERS)
def test_real_map_names_match_the_trial_table(real, localizer):
    space = None
    for sub in SUBJECTS:
        trials = real.read_trials(localizer, sub)
        if localizer == "floc":
            shown = [f"{c}_rep-{r}" for c, r in zip(trials["clip"], trials["rep"])]
        else:
            shown = [f"run-{r:02d}_{d}" for r, d in zip(trials["run"], trials["label"])]
        header = nib.load(real.cifti_path(localizer, sub, "betas")).header
        assert list(header.get_axis(0).name) == [
            f"trial-{t:03d}_{s}" for t, s in zip(trials["session_trial"], shown)
        ]
        means = nib.load(real.cifti_path(localizer, sub, "conditionmeans")).header
        assert list(means.get_axis(0).name) == real.conditions(localizer)
        space = space or Grayordinates(header.get_axis(1))
        assert Grayordinates(header.get_axis(1)) == space


@pytest.mark.cluster
@pytest.mark.parametrize("localizer, n_trials", [("floc", 360), ("time", 300)])
def test_real_condition_means_equal_the_mean_of_their_trials(real, localizer, n_trials):
    for sub in SUBJECTS:
        # one hemisphere of the cortex in half of the subjects, subcortex in the others
        part = {"structure": "cortex" if sub % 2 else "subcortex", "hemi": "R"}
        betas = real.read_betas(localizer, sub, **part)
        assert len(betas) == n_trials
        means = real.read_betas(localizer, sub, mean=True, **part)
        shown = _condition_column(real.read_trials(localizer, sub))
        for row, condition in zip(means, real.conditions(localizer)):
            trials = betas[shown == condition]
            assert len(trials) == 30
            np.testing.assert_allclose(row, trials.mean(axis=0, dtype=np.float64), rtol=1e-6)


@pytest.mark.cluster
def test_real_volume_betas_equal_the_glmsingle_session_file(real, aot_config):
    """Exactly, for both localizers; and 0 outside the analysed mask."""
    session = np.asarray(nib.load(
        aot_config.path("glmsingle") / "per_session/sub-002/ses-fLocDur/space-T1w_res-2p0mm"
        / "sub-002_ses-fLocDur_space-T1w_res-2p0mm_model-TYPED_desc-betasmd.nii.gz"
    ).dataobj)
    used = []
    for localizer in TRIAL_LOCALIZERS:
        mask_path = real.resolve(localizer, "mask", sub=2, space="T1w", resolution="2p0mm")
        mask = nib.load(mask_path).get_fdata() > 0
        trials = real.read_trials(localizer, 2)
        betas = real.read_betas(localizer, 2, space="T1w")
        np.testing.assert_array_equal(betas[:, mask], session[mask][:, trials["session_trial"]].T)
        assert np.all(betas[:, ~mask] == 0)
        used += list(trials["session_trial"])
        means = real.read_betas(localizer, 2, space="T1w", mean=True)
        first = real.conditions(localizer)[0]
        effect = real.read_map(localizer, 2, f"{first}VsBaseline", stat="effect")
        np.testing.assert_allclose(means[0], effect, rtol=1e-4, atol=1e-5)
    assert sorted(used) == list(range(660))


@pytest.mark.cluster
@pytest.mark.parametrize("localizer", TRIAL_LOCALIZERS)
def test_real_rows_are_the_same_trials_in_both_spaces(real, localizer):
    """The brain-wide response follows the other space best without any shift of the rows."""
    volume = real.read_betas(localizer, 7, space="T1w")
    mask_path = real.resolve(localizer, "mask", sub=7, space="T1w", resolution="2p0mm")
    volume = np.median(volume[:, nib.load(mask_path).get_fdata() > 0], axis=1)
    cifti = np.nanmedian(real.read_betas(localizer, 7), axis=1)
    r = _correlation_by_lag(volume[:, None], cifti[:, None])
    assert max(r, key=r.get) == 0
    assert r[0] > 0.95                       # neighbouring trials: about 0.56


@pytest.mark.cluster
def test_real_selection_does_not_load_the_whole_file(real):
    """Beyond parsing the header (84 MB at its peak), a small structure costs nothing."""
    def peak_bytes(read):
        tracemalloc.start()
        try:
            read()
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    real.read_trials("floc", 1)
    path = real.cifti_path("floc", 1, "betas")
    header = peak_bytes(lambda: Grayordinates.from_file(path).select("THALAMUS_LEFT"))
    part = peak_bytes(lambda: real.read_betas("floc", 1, structure="THALAMUS_LEFT"))
    assert part - header < 10e6
    assert path.stat().st_size > 240e6


@pytest.mark.cluster
def test_real_prf_timeseries(real):
    whole, seconds = real.read_timeseries("prf", 5)
    assert whole.shape == (340, 170494)
    np.testing.assert_allclose(seconds, np.arange(340) * 0.9)
    # baseline 100: the screen is blank during the first 30 volumes
    assert abs(np.nanmedian(whole[:30]) - 100) < 0.1

    kwargs = {"structure": "cortex", "hemi": "L"}
    runs = np.stack([real.read_timeseries("prf", 5, run=r, **kwargs)[0] for r in range(1, 11)])
    median = real.read_timeseries("prf", 5, **kwargs)[0]
    missing = np.isnan(median).any(axis=0)
    np.testing.assert_array_equal(missing, np.isnan(runs).any(axis=(0, 1)))
    # The stored median was taken over voxels and then resampled, so it is close
    # to the median of the resampled runs without being equal to it.
    r = _correlation_by_lag(np.median(runs[:, :, ~missing], axis=0), median[:, ~missing])
    assert max(r, key=r.get) == 0
    assert r[0] > 0.85                       # one volume off: about 0.57


@pytest.mark.cluster
def test_real_prf_runs_exist_for_every_subject(real):
    for sub in SUBJECTS:
        assert real.cifti_path("prf", sub, "medianpsc").exists()
        assert all(real.cifti_path("prf", sub, "psc", run=r).exists() for r in range(1, 11))


@pytest.mark.cluster
def test_real_reliability_null(real):
    assert real.reliability_null("time", 1)["p95"] == pytest.approx(0.368426, abs=1e-6)
    for resolution in ("2p0mm", "1p25mm"):
        for sub in SUBJECTS:
            null = real.reliability_null("time", sub, resolution=resolution)
            assert abs(null["mean"]) < 0.03
            assert null["p50"] < null["p95"] < null["p99"]
            assert 0.33 < null["p95"] < 0.38

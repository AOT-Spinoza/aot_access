"""Tests for AOTSubject — the per-subject access object."""

import numpy as np
import pytest

from AOTaccess.subject import AOTSubject


# ----- pure-unit (no cluster data needed) ----------------------------------


class _StubRoi:
    """Stand-in for ROIAccess used by the _resolve_roi_query 'all' branch.

    Mirrors the real manifest: rois() pools names across atlases, while
    atlas_rois() partitions them per atlas.
    """
    def rois(self, subject=None):
        return ["A", "B", "C"]

    def atlas_rois(self, atlas):
        return {"demo": ["A", "B", "C"], "other": ["C", "D"]}[atlas]


def _stub_subject():
    s = AOTSubject.__new__(AOTSubject)
    s.roi = _StubRoi()
    s.sub = 1
    return s


def test_resolve_roi_query_single_name():
    assert _stub_subject()._resolve_roi_query("V1v", "demo") == ["V1v"]


def test_resolve_roi_query_all():
    assert _stub_subject()._resolve_roi_query("all", "demo") == ["A", "B", "C"]


def test_resolve_roi_query_all_is_restricted_to_the_atlas():
    """'all' must not expand to ROIs another atlas owns."""
    assert _stub_subject()._resolve_roi_query("all", "other") == ["C"]


def test_resolve_roi_query_list_dedupes_and_preserves_order():
    s = _stub_subject()
    assert s._resolve_roi_query(["X", "all", "X"], "demo") == [
        "X", "A", "B", "C"
    ]


def test_resolve_roi_query_rejects_bad_type():
    with pytest.raises(TypeError):
        _stub_subject()._resolve_roi_query(123, "demo")


def test_trial_data_hands_over_to_the_builder(monkeypatch):
    from AOTaccess import trial_data

    monkeypatch.setattr(
        trial_data, "build_trial_data", lambda subject, gaze, behavior: (subject, gaze, behavior)
    )
    s = _stub_subject()
    assert s.trial_data() == (s, True, True)
    assert s.trial_data(gaze=False, behavior=False) == (s, False, False)


# ----- cluster integration tests --------------------------------------------


@pytest.fixture
def sub1(aot_config):
    return AOTSubject(1, config=aot_config)


@pytest.mark.cluster
def test_discovery_methods(sub1):
    assert sub1.sessions() == list(range(1, 13)) + ['fLocDur']
    assert sub1.runs(1) == list(range(1, 11))
    assert len(sub1.videos()) > 0


@pytest.mark.cluster
def test_brain_mask_caches_and_counts(sub1):
    """Default brain mask = dilated FreeSurfer cortex GM (~98 k at 2 mm)."""
    m1 = sub1.get_brain_mask()
    assert m1 is sub1.get_brain_mask()           # cached identity
    assert m1.shape == (69, 81, 86)
    assert sub1.get_n_voxels() == int(m1.sum()) > 0
    # Default flipped to cortex_dil: ~98 k voxels at 2 mm; the underlying
    # mask file is the dilated anatomical cortex.
    assert sub1.default_mask == "cortex_dil"
    cortex_dil = sub1.get_gray_matter_mask("cortex_dil")
    assert np.array_equal(m1, cortex_dil)


@pytest.mark.cluster
def test_get_betas_trial_voxel_shape(sub1):
    # per-session ses-01 has 720 trials; V1v has ~572 voxels — both intersect brain
    betas = sub1.get_betas(ses=1, roi="V1v")
    assert betas.ndim == 2
    assert betas.shape[0] == 720
    assert betas.shape[1] > 0


@pytest.mark.cluster
def test_get_video_betas_two_repetitions(sub1):
    bv = sub1.get_video_betas(1, direction="fw", roi="V1v")
    assert bv.shape[0] == 2                       # two timepoints
    bv_avg = sub1.get_video_betas(1, direction="fw", roi="V1v", average_repeats=True)
    assert bv_avg.ndim == 1
    np.testing.assert_allclose(bv.mean(axis=0), bv_avg)


@pytest.mark.cluster
def test_trial_table_structure(sub1):
    t = sub1.trial_table()
    assert len(t) == 10_080                       # 12 ses * 10 run * 84 events
    assert int(t.is_blank.sum()) == 1_440         # 12 blanks/run * 120
    # every (video, direction) appears exactly twice across the subject, with rep ∈ {0, 1}
    stim = t[~t.is_blank]
    grouped = stim.groupby(["video", "direction"]).rep.agg(["min", "max", "count"])
    assert grouped["min"].eq(0).all()
    assert grouped["max"].eq(1).all()
    assert grouped["count"].eq(2).all()
    # the numbers that link a trial to events.tsv and to its row of the betas
    first = sub1.bids.read_events_tsv(1, 3, 2)
    movies = [e for e in first if e["event_type"] == "movie"]
    rows = sub1.trial_info(ses=3, run=2)
    assert rows.trial_nr.tolist() == [int(e["trial_nr"]) for e in movies]
    assert t[t.is_blank].beta_index.isna().all()
    for _, shown in stim.groupby("ses"):
        assert shown.beta_index.tolist() == list(range(720))


@pytest.mark.cluster
def test_get_run_betas_shape(sub1):
    run = sub1.get_run_betas(ses=1, run=1, roi="V1v")
    assert run.shape[0] == 72                     # 72 stim trials per run
    assert run.shape[1] > 0


@pytest.mark.cluster
def test_to_nifti_roundtrip_in_roi(sub1):
    mask = sub1.get_roi_mask("V1v")
    n = int(mask.sum())
    vals = np.arange(n, dtype=float)
    img = sub1.to_nifti(vals, roi="V1v")
    arr = img.get_fdata()
    np.testing.assert_array_equal(arr[mask], vals)


@pytest.mark.cluster
def test_voxel_coords_match_brain_count(sub1):
    coords = sub1.get_voxel_coordinates()
    assert coords.shape == (sub1.get_n_voxels(), 3)


@pytest.mark.cluster
def test_sessions_for_video(sub1):
    """Each AOT video appears exactly twice per subject across all sessions."""
    # Pick a video that is definitely present.
    v = sub1.videos(direction="fw")[0]
    sessions = sub1.sessions_for_video(v, direction="fw")
    assert all(isinstance(s, int) for s in sessions)
    # Two chronological appearances, in practice always in one session.
    appearances = sub1.trial_table().query(
        "video == @v and direction == 'fw'"
    )
    assert len(appearances) == 2
    assert set(sessions) == set(appearances.ses.tolist())


@pytest.mark.cluster
def test_read_glmsingle_output_and_listing(sub1):
    """Generic GLMsingle output reader on the subject."""
    descs = sub1.available_glmsingle_outputs(ses=1)
    assert "HRFindex" in descs
    hrf_idx = sub1.read_glmsingle_output(ses=1, desc="HRFindex", roi="V1v")
    # Flat over (brain ∩ V1v) — 1-D.
    assert hrf_idx.ndim == 1
    assert hrf_idx.shape[0] > 0


@pytest.mark.cluster
def test_get_gray_matter_mask_binary_variant(sub1):
    """Binary variants return bool and slot into mask= cleanly."""
    gm = sub1.get_gray_matter_mask()                # cortex, bool
    assert gm.dtype == bool
    assert gm.shape == sub1.get_brain_mask().shape
    # Cortex GM is in the 30k-200k range across subjects/resolutions.
    assert 30_000 < int(gm.sum()) < 200_000
    # Passes as a custom mask on the betas pipeline:
    betas = sub1.get_betas(ses=1, mask=gm)
    expected_vox = int((gm & sub1.get_brain_mask()).sum())
    assert betas.shape == (720, expected_vox)


@pytest.mark.cluster
def test_get_gray_matter_mask_sm_returns_float(sub1):
    """Soft variant returns float — user thresholds before passing as mask."""
    sm = sub1.get_gray_matter_mask(variant="cortex_sm")
    assert sm.dtype != bool
    assert 0.0 <= sm.min() and sm.max() <= 1.0
    # Thresholding yourself is one line and goes through `mask=`.
    betas = sub1.get_betas(ses=1, mask=(sm > 0.5))
    assert betas.shape[0] == 720 and betas.shape[1] > 0


@pytest.mark.cluster
def test_get_gray_matter_mask_variants_cached(sub1):
    """Each variant is cached; identity holds across repeat calls."""
    a = sub1.get_gray_matter_mask(variant="cortex")
    b = sub1.get_gray_matter_mask(variant="cortex")
    assert a is b                                    # cached
    c = sub1.get_gray_matter_mask(variant="cortex_dil")
    assert c is not a
    assert int(c.sum()) > int(a.sum())               # dilated is larger


# ---------------------------------------------------------------------------
# default-mask flip + signal-mask siblings
# ---------------------------------------------------------------------------


def test_default_mask_rejects_unknown():
    """Pure-unit: validation runs in __init__, before any data access."""
    with pytest.raises(ValueError) as ei:
        AOTSubject(1, default_mask="bogus")
    assert "default_mask" in str(ei.value)
    assert "bogus" in str(ei.value)


@pytest.mark.cluster
def test_default_mask_opt_in_cortex(aot_config):
    """`default_mask='cortex'` returns the (undilated) GM mask."""
    sub = AOTSubject(1, config=aot_config, default_mask="cortex")
    bm = sub.get_brain_mask()
    gm = sub.get_gray_matter_mask("cortex")
    assert np.array_equal(bm, gm)


@pytest.mark.cluster
def test_default_mask_opt_in_cortex_sm(aot_config):
    """`default_mask='cortex_sm'` returns soft cortex thresholded at 0.5."""
    sub = AOTSubject(1, config=aot_config, default_mask="cortex_sm")
    bm = sub.get_brain_mask()
    sm = sub.get_gray_matter_mask("cortex_sm")
    assert bm.dtype == bool
    assert np.array_equal(bm, sm > 0.5)


@pytest.mark.cluster
def test_default_mask_r2_and_ncsnr_are_synonyms(aot_config):
    """`default_mask='r2'` is an alias for `default_mask='ncsnr'`."""
    sub_r2 = AOTSubject(1, config=aot_config, default_mask="r2")
    sub_nc = AOTSubject(1, config=aot_config, default_mask="ncsnr")
    assert np.array_equal(sub_r2.get_brain_mask(), sub_nc.get_brain_mask())
    # And both equal `get_glmsingle_ncsnr_mask()` at its default threshold.
    sub_default = AOTSubject(1, config=aot_config)
    assert np.array_equal(
        sub_r2.get_brain_mask(), sub_default.get_glmsingle_ncsnr_mask()
    )


@pytest.mark.cluster
def test_glmsingle_ncsnr_mask_cached_per_threshold(sub1):
    """Cache keys on threshold — same threshold returns identical array."""
    a = sub1.get_glmsingle_ncsnr_mask()                  # default thr=0
    assert a is sub1.get_glmsingle_ncsnr_mask()          # cached
    b = sub1.get_glmsingle_ncsnr_mask(threshold=0.05)
    assert b is not a
    # Tighter mask: strict subset of the looser one.
    assert int(b.sum()) < int(a.sum())
    assert (b & ~a).sum() == 0


@pytest.mark.cluster
def test_glmsingle_r2_mask_legacy(sub1):
    """Legacy R²>0 mask is still reachable as a diagnostic sibling."""
    r2 = sub1.get_glmsingle_r2_mask(ses=1)
    assert r2.dtype == bool
    assert r2 is sub1.get_glmsingle_r2_mask(ses=1)        # cached per session
    # And it's NOT the default brain mask any more (which is cortex_dil).
    assert not np.array_equal(r2, sub1.get_brain_mask())


@pytest.mark.cluster
def test_to_torch_dataset(sub1):
    torch = pytest.importorskip("torch")
    ds = sub1.to_torch_dataset(direction="fw", roi="V1v", videos=[1, 2, 3])
    assert len(ds) == 3                                    # one per video (averaged)
    sample = ds[0]
    assert sample["video"] == 1
    assert sample["direction"] == "fw"
    assert sample["rep"] is None                           # averaged
    assert isinstance(sample["betas"], torch.Tensor)
    assert sample["betas"].dtype == torch.float32
    # Without averaging: two items per video.
    ds_split = sub1.to_torch_dataset(
        direction="fw", roi="V1v", videos=[1, 2], average_repeats=False,
    )
    assert len(ds_split) == 4
    assert ds_split[0]["rep"] == 0 and ds_split[1]["rep"] == 1

"""Tests for the AOTAccess facade."""

import numpy as np
import pytest

from AOTaccess.aot_access import AOTAccess


def test_facade_instantiates_without_arguments():
    a = AOTAccess()
    for name in (
        "glmsingle_access",
        "roi_access",
        "bids_access",
        "preproced_access",
        "expdesign_access",
    ):
        assert hasattr(a, name)


def test_facade_shares_one_config_across_accessors():
    a = AOTAccess()
    assert a.glmsingle_access.config is a.config
    assert a.roi_access.config is a.config


@pytest.mark.cluster
def test_extract_betas_in_roi(aot_config):
    a = AOTAccess(config=aot_config)
    betas = a.extract_betas_in_roi(1, 1, "V1v")
    assert betas.ndim == 2
    assert betas.shape[0] > 0


@pytest.mark.cluster
def test_read_betas_from_video(aot_config):
    """The per-video files hold z-scores; the facade used to ask for raw ones."""
    a = AOTAccess(config=aot_config)
    both = a.read_betas_from_video(1, 1, direction="rv")
    assert both.shape == (2, 69, 81, 86)
    subject = a.subject(1)
    np.testing.assert_array_equal(
        both[:, subject.get_roi_mask("V1v")], subject.get_video_betas(1, "rv", roi="V1v")
    )


@pytest.mark.cluster
def test_read_roi_mask_on_epi_grid(aot_config):
    a = AOTAccess(config=aot_config)
    mask = a.read_roi_mask(1, "V1v")
    assert mask.shape == (69, 81, 86)


@pytest.mark.cluster
def test_facade_reads_an_atlas_with_a_non_default_cons(aot_config):
    """fs_aseg ships only cons='labels'; the facade must delegate the default."""
    a = AOTAccess(config=aot_config)
    mask = a.read_roi_mask(6, "Left_Hippocampus", atlas="fs_aseg")
    assert mask.shape == (65, 75, 86)
    assert mask.sum() > 0


@pytest.mark.cluster
def test_read_session_from_video(aot_config):
    """The previously-broken facade method now returns valid sessions."""
    a = AOTAccess(config=aot_config)
    sessions = a.read_session_from_video(sub=1, video=1)
    assert isinstance(sessions, list)
    assert len(sessions) >= 1
    assert all(isinstance(s, int) and 1 <= s <= 10 for s in sessions)

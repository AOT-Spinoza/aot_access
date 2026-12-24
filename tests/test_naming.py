"""Unit tests for the BIDS identifier formatting helpers."""

import numpy as np
import pytest

from AOTaccess.naming import fmt_sub, fmt_ses, fmt_run, fmt_video


def test_fmt_sub_zero_pads_int():
    assert fmt_sub(1) == "001"
    assert fmt_sub(42) == "042"


def test_fmt_sub_strips_prefix_and_passes_strings():
    assert fmt_sub("sub-007") == "007"
    assert fmt_sub("007") == "007"


def test_fmt_ses_int_is_two_digits():
    assert fmt_ses(1) == "01"
    assert fmt_ses(10) == "10"


def test_fmt_ses_string_session_passthrough():
    # localizer sessions are strings and must survive unchanged
    assert fmt_ses("pRF") == "pRF"
    assert fmt_ses("fLocDur") == "fLocDur"
    assert fmt_ses("ses-fLocDur") == "fLocDur"


def test_fmt_run():
    assert fmt_run(1) == "01"
    assert fmt_run("all") == "all"
    assert fmt_run("run-02") == "02"


@pytest.mark.parametrize("number", [np.int64(8), np.int32(8), np.float64(8), 8.0])
def test_numbers_from_a_table_are_padded_like_integers(number):
    assert (fmt_sub(number), fmt_ses(number), fmt_run(number), fmt_video(number)) == (
        "008", "08", "08", "0008")


def test_strings_of_digits_are_padded_like_numbers():
    assert (fmt_sub("8"), fmt_ses("8"), fmt_run("8"), fmt_video("8")) == ("008", "08", "08", "0008")
    assert (fmt_ses("ses-8"), fmt_run("08"), fmt_video("0008")) == ("08", "08", "0008")
    assert fmt_run("01flicker") == "01flicker"


def test_other_numbers_are_not_rounded():
    assert fmt_video(8.5) == "8.5"
    assert fmt_ses(float("nan")) == "nan"


def test_fmt_video():
    assert fmt_video(1) == "0001"
    assert fmt_video(1234) == "1234"

"""BIDS-style identifier formatting, shared across the access modules.

Subjects and runs are integers and get zero-padded. Sessions may be integers
(the main AOT task — ``ses-01`` … ``ses-12``) or strings (localizer sessions
such as ``pRF``, ``fLocDur``); :func:`fmt_ses` handles both. Each helper
also accepts an already-formatted value or a full ``sub-``/``ses-``/``run-``
token and returns the bare identifier, so callers can pass either form. A
string of digits is padded like the number: ``'1'`` and ``1`` are the same.

Any whole number counts as an integer, including numpy integers and floats
such as ``8.0``: a table column with gaps, like ``video`` in
:meth:`AOTSubject.trial_table`, holds floats.
"""

from numbers import Real


def _fmt(value, width, prefix=""):
    if isinstance(value, Real) and float(value).is_integer():
        value = int(value)
    s = str(value)
    if s.startswith(prefix):
        s = s[len(prefix):]
    return s.zfill(width) if s.isdigit() else s


def fmt_sub(sub):
    """Format a subject identifier: ``1`` -> ``'001'``, ``'sub-001'`` -> ``'001'``."""
    return _fmt(sub, 3, "sub-")


def fmt_ses(ses):
    """Format a session identifier: ``1`` -> ``'01'``, ``'pRF'`` -> ``'pRF'``.

    Integer sessions are zero-padded to two digits; the names of localizer
    sessions (``'pRF'``, ``'fLocDur'``) pass through unchanged. A leading
    ``ses-`` is stripped.
    """
    return _fmt(ses, 2, "ses-")


def fmt_run(run):
    """Format a run identifier: ``1`` -> ``'01'``, ``'all'`` -> ``'all'``."""
    return _fmt(run, 2, "run-")


def fmt_video(video):
    """Format a video identifier: ``1`` -> ``'0001'``."""
    return _fmt(video, 4)

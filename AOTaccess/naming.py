"""BIDS-style identifier formatting, shared across the access modules.

Subjects and runs are integers and get zero-padded. Sessions may be integers
(the main AOT task — ``ses-01`` … ``ses-12``) or strings (localizer sessions
such as ``pRF``, ``fLOC``, ``time``); :func:`fmt_ses` handles both. Each helper
also accepts an already-formatted value or a full ``sub-``/``ses-``/``run-``
token and returns the bare identifier, so callers can pass either form.

Any whole number counts as an integer, including numpy integers and floats
such as ``8.0``: a table column with gaps, like ``video`` in
:meth:`AOTSubject.trial_table`, holds floats.
"""

from numbers import Real


def _is_whole(value):
    return isinstance(value, Real) and float(value).is_integer()


def fmt_sub(sub):
    """Format a subject identifier: ``1`` -> ``'001'``, ``'sub-001'`` -> ``'001'``."""
    if _is_whole(sub):
        return f"{int(sub):03d}"
    s = str(sub)
    return s[len("sub-"):] if s.startswith("sub-") else s


def fmt_ses(ses):
    """Format a session identifier: ``1`` -> ``'01'``, ``'pRF'`` -> ``'pRF'``.

    Integer sessions are zero-padded to two digits; string sessions (localizers
    such as ``'pRF'``, ``'fLOC'``, ``'time'``) pass through unchanged. A leading
    ``ses-`` is stripped.
    """
    if _is_whole(ses):
        return f"{int(ses):02d}"
    s = str(ses)
    return s[len("ses-"):] if s.startswith("ses-") else s


def fmt_run(run):
    """Format a run identifier: ``1`` -> ``'01'``, ``'all'`` -> ``'all'``."""
    if _is_whole(run):
        return f"{int(run):02d}"
    s = str(run)
    return s[len("run-"):] if s.startswith("run-") else s


def fmt_video(video):
    """Format a video identifier: ``1`` -> ``'0001'``."""
    if _is_whole(video):
        return f"{int(video):04d}"
    return str(video)

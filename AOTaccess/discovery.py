"""Filesystem- and manifest-backed discovery for the AOT dataset.

Free functions that answer "what subjects / sessions / runs / videos /
atlases / ROIs / localizers are actually present?" without the caller having
to guess identifiers. Everything is read directly from the configured stores
(glmsingle / aot_prep / bids / roi / localizers); manifests are consulted where
they exist.
"""

import re

from AOTaccess.config import Config
from AOTaccess.naming import fmt_sub, fmt_ses


_VIDEO_DESC_RE = re.compile(r"_desc-(\d{4})(?:betas|betaszscore)")
_RUN_RE = re.compile(r"_run-(\d+)_")
_EVENTS_RE = re.compile(r"(.*_run-(\d+))_events\.tsv$")
_SES_RE = re.compile(r"^ses-(.+)$")
_SUB_RE = re.compile(r"^sub-(\d+)$")


def _cfg(config):
    return config if config is not None else Config()


def subjects(config=None):
    """Subjects with main-task GLMsingle data, as a sorted list of ints."""
    cfg = _cfg(config)
    base = cfg.path("glmsingle") / "per_session"
    if not base.exists():
        return []
    out = []
    for p in base.iterdir():
        m = _SUB_RE.match(p.name)
        if m and p.is_dir():
            out.append(int(m.group(1)))
    return sorted(out)


def sessions(sub, config=None):
    """Sessions present for a subject's main-task GLMsingle outputs.

    Returns a sorted list — integers for AOT-task sessions (``1`` … ``12``)
    and strings for non-integer session labels (e.g. ``"pRF"``) if present.
    """
    cfg = _cfg(config)
    sub_dir = cfg.path("glmsingle") / "per_session" / f"sub-{fmt_sub(sub)}"
    if not sub_dir.exists():
        return []
    out = []
    for p in sub_dir.iterdir():
        if not p.is_dir():
            continue
        m = _SES_RE.match(p.name)
        if not m:
            continue
        token = m.group(1)
        out.append(int(token) if token.isdigit() else token)
    # ints sort before strings; partition then sort each
    ints = sorted(x for x in out if isinstance(x, int))
    strs = sorted(x for x in out if isinstance(x, str))
    return ints + strs


def _runs_in(folder, pattern):
    """Run numbers that ``pattern`` finds in the file names of a folder."""
    if not folder.exists():
        return set()
    matches = (pattern.search(p.name) for p in folder.iterdir())
    return {int(m.group(1)) for m in matches if m}


def _design_runs(cfg, sub, ses):
    """Runs with a design matrix, i.e. the runs GLMsingle was given."""
    folder = cfg.path("glmsingle") / "per_session" / "design"
    # these file names hold the subject with two digits
    prefix = f"design_sub_{int(fmt_sub(sub)):02d}_ses_{fmt_ses(ses)}"
    return _runs_in(folder, re.compile(prefix + r"_run_(\d+)\.npy$"))


def _recorded_runs(cfg, sub, ses):
    """Runs with events and settings in BIDS; aborted runs have no settings."""
    folder = cfg.path("bids") / f"sub-{fmt_sub(sub)}" / f"ses-{fmt_ses(ses)}" / "func"
    if not folder.exists():
        return set()
    names = {p.name for p in folder.iterdir()}
    matches = (_EVENTS_RE.match(name) for name in names)
    return {int(m.group(2)) for m in matches if m and f"{m.group(1)}_expsettings.yml" in names}


def runs(sub, ses, config=None):
    """Runs that were analysed for (sub, ses), as a sorted list of ints.

    Read from the GLMsingle design files, which exist for exactly those runs of
    the main task. Without them (localizer sessions, or a download of a part of
    the dataset) the list comes from the preprocessed BOLD, and without that
    from the BIDS folder. BIDS also holds aborted runs that were never analysed;
    those are left out.
    """
    cfg = _cfg(config)
    preprocessed = cfg.path("preproced") / f"sub-{fmt_sub(sub)}" / f"ses-{fmt_ses(ses)}" / "func"
    found = (
        _design_runs(cfg, sub, ses)
        or _runs_in(preprocessed, _RUN_RE)
        or _recorded_runs(cfg, sub, ses)
    )
    return sorted(found)


def videos(sub, direction="fw", resolution="2p0mm", config=None):
    """Unique video ids with per-video GLMsingle betas for this subject."""
    cfg = _cfg(config)
    d = (
        cfg.path("glmsingle") / "per_video"
        / f"sub-{fmt_sub(sub)}" / f"space-T1w_res-{resolution}" / direction
    )
    if not d.exists():
        return []
    found = set()
    for f in d.iterdir():
        m = _VIDEO_DESC_RE.search(f.name)
        if m:
            found.add(int(m.group(1)))
    return sorted(found)


def atlases(config=None):
    """ROI atlases declared in the ROI manifest."""
    from AOTaccess.roi_access import ROIAccess
    return ROIAccess(config=_cfg(config)).atlases()


def rois(subject=None, config=None):
    """ROI names (all, or those available for a given subject)."""
    from AOTaccess.roi_access import ROIAccess
    return ROIAccess(config=_cfg(config)).rois(subject=subject)


def localizers(config=None):
    """Localizer names with a manifest in the localizers store."""
    from AOTaccess.localizer_access import LocalizerAccess
    return LocalizerAccess(config=_cfg(config)).localizers()

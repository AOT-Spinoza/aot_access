"""Per-run experiment logs, stored next to the BIDS functional images."""

import csv

from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.naming import fmt_sub, fmt_ses, fmt_run


class ExpLogAccess:
    def __init__(self, root_dir=None, config=None):
        """Initialize the ExpLogAccess instance.

        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self.bids_dir = self.config.path("bids")

    def get_func_dir(self, sub, ses):
        """``bids/aot/sub-XXX/ses-NN/func``."""
        return self.bids_dir / f"sub-{fmt_sub(sub)}" / f"ses-{fmt_ses(ses)}" / "func"

    def _run_file(self, sub, ses, run, suffix, task="AOT"):
        return self.get_func_dir(sub, ses) / (
            f"sub-{fmt_sub(sub)}_ses-{fmt_ses(ses)}_task-{task}_run-{fmt_run(run)}_{suffix}"
        )

    def _existing(self, sub, ses, run, suffix):
        """Path of a run's file, or a :class:`DataNotFoundError` naming it."""
        path = self._run_file(sub, ses, run, suffix)
        if not path.exists():
            raise DataNotFoundError(f"{suffix} not found (sub={sub}, ses={ses}, run={run}): {path}")
        return path

    def read_events_tsv(self, sub, ses, run):
        """Rows of a run's ``events.tsv`` as dicts of strings."""
        with open(self._existing(sub, ses, run, "events.tsv"), "r") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def get_eyetrack_edf(self, sub, ses, run):
        """Path of a run's EyeLink recording (``.edf``), which must exist.

        The recordings are already converted: use
        :class:`~AOTaccess.eyetracking_access.EyetrackingAccess` for gaze.
        """
        return self._existing(sub, ses, run, "eyetrack.edf")

    def get_frames_pdf(self, sub, ses, run):
        """Path of a run's frame-timing plot (``.pdf``). Existence is not checked."""
        return self._run_file(sub, ses, run, "frames.pdf")

    def read_lot_txt(self, sub, ses, run):
        """Text of a run's experiment log."""
        with open(self._existing(sub, ses, run, "log.txt"), "r") as f:
            return f.read()

    def read_scanphyslog_log(self, sub, ses, run):
        """Text of a run's scanner physiology log (cardiac and respiratory)."""
        # About a quarter of these files say task-aot instead of task-AOT.
        lower = self._run_file(sub, ses, run, "scanphyslog.log", task="aot")
        path = lower if lower.exists() else self._existing(sub, ses, run, "scanphyslog.log")
        with open(path, "r") as f:
            return f.read()

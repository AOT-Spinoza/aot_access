"""Experiment design per run: which movie was shown when.

The movie order is read from the ``events.tsv`` files in the BIDS folder, which
every user of the dataset has.
"""

import re

from AOTaccess import discovery
from AOTaccess.bids_access import BidsAccess
from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError

# matches the trailing "NNNN_fw.mp4" or "NNNN_rv.mp4" in an events.tsv movie_file
_MOVIE_RE = re.compile(r"\d{4}_(?:fw|rv)\.mp4$")


class ExpDesignAccess:
    def __init__(self, root_dir=None, config=None):
        """Initialize the ExpDesignAccess instance.

        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self.bids = BidsAccess(config=self.config)

    def runs(self, sub, ses):
        """Runs of a session that were analysed (see :func:`AOTaccess.discovery.runs`)."""
        found = discovery.runs(sub, ses, config=self.config)
        if not found:
            raise DataNotFoundError(
                f"No runs found for sub={sub} ses={ses} under {self.bids.get_func_dir(sub, ses)}"
            )
        return found

    def run_movies(self, sub, ses, run):
        """Movie file names of one run in the order of presentation.

        One entry per movie event (84 per run): ``'NNNN_fw.mp4'``,
        ``'NNNN_rv.mp4'`` or ``'blank'``.
        """
        movies = []
        for event in self.bids.read_events_tsv(sub, ses, run):
            if event["event_type"] != "movie":
                continue
            name = event["movie_file"].strip()
            if name != "blank":
                match = _MOVIE_RE.search(name)
                if match is None:
                    raise ValueError(
                        f"Unexpected movie file {name!r} in the events of "
                        f"sub={sub} ses={ses} run={run}"
                    )
                name = match.group(0)
            movies.append(name)
        return movies

    def read_expdesign_file(self, sub, ses, run):
        """The design of one run as ``{"stimuli": {"movie_files": [...]}}``.

        The list is that of :meth:`run_movies`.
        """
        return {"stimuli": {"movie_files": self.run_movies(sub, ses, run)}}

    def read_session_expdesign(self, sub, ses):
        """The movie list of every run in a session, as a list of lists."""
        return [self.run_movies(sub, ses, run) for run in self.runs(sub, ses)]

    def append_all_trials_without_blanks(self, sub, ses):
        """All movie file names of a session in order, without the blanks.

        Entry ``i`` is trial ``i`` of the session's betas (720 per session).
        """
        return [
            movie
            for movies in self.read_session_expdesign(sub, ses)
            for movie in movies
            if movie != "blank"
        ]

    def get_session_video_indexes(self, sub, ses):
        """Video indexes (``'0001'``, ...) of every non-blank trial of a session, in order."""
        return [name.split("_")[0] for name in self.append_all_trials_without_blanks(sub, ses)]

    def get_session_uniqe_video_indexes(self, sub, ses):
        """The different video indexes of a session, sorted (180 per session).

        Forward and reversed showings of a video count as one.
        """
        return sorted(set(self.get_session_video_indexes(sub, ses)))

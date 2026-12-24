"""The memory task done in the scanner at the end of every main session.

After the movie runs the subject saw a series of still pictures, one frame of a
video each, and pressed a key for each at their own pace. What the task was
follows from the files of all 96 sessions (8 subjects, 12 sessions):

* 360 pictures per session, 180 in the first ten sessions of sub-001 and the
  first six of sub-002. No picture repeats within a session.
* Exactly half of them come from the videos shown in that session. When there
  are 360 pictures, that is each of the session's 180 videos. The other half are
  lures: videos shown to the subject in an earlier session (8042 pictures over
  the dataset), in a later one (7643) or never (155). A video belongs to one
  session per subject, so these cases do not overlap.
* All pictures come from the forward version of the video. In the session itself
  every video is shown in both directions, so the direction says nothing about
  what the subject saw.
* The task followed the movie runs: videos last shown in the last run are
  recognised as often (86 %) as all others (85 %).

The keys are ``j`` and ``k``. **``j`` is taken to mean "this was shown today" and
``k`` "it was not". This is inferred from the answers**; neither the experiment
code nor written instructions for this task are part of the dataset. The
evidence: subjects pressed ``j`` for 85.1 % of the pictures from the session and
for 6.4 % of the lures. ``j`` is more frequent for shown videos in each of the 96
sessions (smallest difference 34 percentage points, largest Fisher exact p
7e-12). It is not "I have ever seen this": videos from earlier sessions get ``j``
in 7.1 % of cases. Read this way, 89.4 % of all answers are correct, and
between 67 % and 99 % in single sessions.
"""

import csv
import os
import re

import pandas as pd

from AOTaccess import discovery
from AOTaccess.config import Config
from AOTaccess.errors import DataNotFoundError
from AOTaccess.expdesign_access import ExpDesignAccess
from AOTaccess.naming import fmt_ses, fmt_sub

# matches the trailing "NNNN_fw.png" of a picture file
_PICTURE_RE = re.compile(r"(\d{4})_(fw|rv)\.png$")
# key -> "this video was shown in the session" (see the module docstring)
_KEYS = {"j": True, "k": False}


class MemoryScoreAccess:
    """Reads the memory task that closed every main session (see the module docstring)."""

    def __init__(self, root_dir=None, config=None):
        """Initialize the MemoryScoreAccess instance.

        Parameters:
            root_dir: If given, resolve paths relative to this dataset root.
            config (Config): An explicit Config; takes precedence over root_dir.
        """
        self.config = config if config is not None else Config(root_dir=root_dir)
        self.bids_dir = self.config.path("bids")

    def get_memory_dir(self, sub: int, ses: int):
        """
        Get the memory directory for a specific subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.

        Returns:
            pathlib.Path: Path to the memory directory.
        """
        return self.bids_dir / f"sub-{fmt_sub(sub)}" / f"ses-{fmt_ses(ses)}" / "beh"

    def _memory_file(self, sub, ses, suffix):
        """Path of a session's memory-task file, or a DataNotFoundError naming it."""
        path = self.get_memory_dir(sub, ses) / (
            f"sub-{fmt_sub(sub)}_ses-{fmt_ses(ses)}_task-memory_run-01_{suffix}"
        )
        if not path.exists():
            raise DataNotFoundError(
                f"Memory-task {suffix} not found (sub={sub}, ses={ses}): {path}"
            )
        return path

    # ------------------------------------------------------------------
    # one row per picture
    # ------------------------------------------------------------------
    def read_memory_responses(self, sub, ses):
        """What was pressed for each picture of one session.

        Returns a DataFrame with one row per picture in the order of
        presentation: ``ses``, ``trial_nr`` (of the task's own ``events.tsv``),
        ``video`` (int), ``direction`` of the picture (always ``"fw"``), ``key``
        (``"j"`` or ``"k"``), ``response`` (``True`` for ``j``, "shown today")
        and ``rt``, the time from picture onset to the key press in seconds.

        What ``j`` and ``k`` mean is inferred from the answers, see the module
        docstring. :meth:`read_memory_trials` adds whether the answer was
        correct.
        """
        events = pd.DataFrame(self.read_memory_events_tsv(sub, ses))
        events["trial_nr"] = events["trial_nr"].astype(int)
        events["onset"] = events["onset"].astype(float)
        pictures = events[events["event_type"] == "picture"]
        names = pictures["picture_file"].str.extract(_PICTURE_RE)
        if names[0].isna().any():
            raise ValueError(
                f"Unexpected picture files in the memory task of sub={sub} ses={ses}: "
                f"{sorted(pictures['picture_file'][names[0].isna()])[:3]}"
            )
        # Each picture has one j/k press in the dataset; other keys start the task.
        presses = events[(events["event_type"] == "response") & events["response"].isin(_KEYS)]
        presses = presses.drop_duplicates("trial_nr").set_index("trial_nr")
        trial_nr = pictures["trial_nr"]
        return pd.DataFrame({
            "ses": ses,
            "trial_nr": trial_nr,
            "video": names[0].astype(int),
            "direction": names[1],
            "key": trial_nr.map(presses["response"]),
            "response": trial_nr.map(presses["response"].map(_KEYS)).astype("boolean"),
            "rt": trial_nr.map(presses["onset"]) - pictures["onset"],
        }).reset_index(drop=True)

    def read_memory_trials(self, sub, ses):
        """The memory task of one session, scored, one row per picture.

        The columns of :meth:`read_memory_responses` plus ``shown`` (the video
        was shown in this session's movie runs, in either direction) and
        ``correct`` (``response == shown``). So hits are the correct rows with
        ``shown``, false alarms the incorrect rows without it. This rests on the
        meaning of the keys, which is inferred (see the module docstring).
        """
        table = self.read_memory_responses(sub, ses)
        videos = ExpDesignAccess(config=self.config).get_session_uniqe_video_indexes(sub, ses)
        table["shown"] = table["video"].isin([int(v) for v in videos])
        table["correct"] = table["response"] == table["shown"]
        return table

    def read_memory_trials_all_sessions(self, sub):
        """:meth:`read_memory_trials` of all main sessions of a subject, in one table."""
        return pd.concat(
            [self.read_memory_trials(sub, ses) for ses in self._sessions(sub)],
            ignore_index=True,
        )

    def _sessions(self, sub):
        """Main-task sessions of a subject (localizer sessions have no memory task)."""
        found = [s for s in discovery.sessions(sub, config=self.config) if isinstance(s, int)]
        if not found:
            raise DataNotFoundError(f"No main-task sessions found for sub={sub}")
        return found

    # ------------------------------------------------------------------
    # files as they are
    # ------------------------------------------------------------------
    def read_memory_csv(self, sub: int, ses: int):
        """
        Read the memory CSV file for a specific subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.

        Returns:
            list of dict: One row per picture: the picture path under ``""``
                and the key under ``"0"``.
        """
        with open(self._memory_file(sub, ses, "output.csv"), "r") as f:
            return list(csv.DictReader(f))

    def read_memory_events_tsv(self, sub: int, ses: int):
        """
        Read the memory events TSV file for a specific subject and session.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.

        Returns:
            list of dict: List of rows read from the TSV file.
        """
        with open(self._memory_file(sub, ses, "events.tsv"), "r") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def read_memory_edf(self, sub: int, ses: int):
        """Path of the EyeLink recording (``.edf``) made during the memory task.

        Raises DataNotFoundError for sub-001 ses-01, the one session without
        it. The recording is not part of the eye-tracking derivative and needs
        an EDF reader.
        """
        return self._memory_file(sub, ses, "eyetrack.edf")

    # ------------------------------------------------------------------
    # videos shown in the session: remembered or not
    # ------------------------------------------------------------------
    def read_memory_csv_cleaned(self, sub: int, ses: int):
        """
        Read and clean the memory CSV file.

        Cleans file names and responses:
          - Extracts video index from a picture file path.
          - Transforms response ('j' to True, 'k' to False, otherwise None).

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.

        Returns:
            list of dict: List of dictionaries with "video_index" and "response".
        """
        return [
            {
                "video_index": os.path.basename(row[""]).split("_")[0],
                "response": _KEYS.get(row["0"]),
            }
            for row in self.read_memory_csv(sub, ses)
        ]

    def memorability_list_from_session(self, sub: int, ses: int):
        """
        Create a list of memorability responses for a given subject and session.

        Only videos shown in the session's movie runs are listed, so a ``True``
        response means the video was remembered.

        Parameters:
            sub (int): Subject number.
            ses (int): Session number.

        Returns:
            list of dict: Each item contains "video_index" and "response"
                           for videos with valid responses.
        """
        shown = set(
            ExpDesignAccess(config=self.config).get_session_uniqe_video_indexes(sub, ses)
        )
        return [
            row for row in self.read_memory_csv_cleaned(sub, ses)
            if row["response"] is not None and row["video_index"] in shown
        ]

    def memorability_list_from_all_sessions(self, sub: int):
        """:meth:`memorability_list_from_session` of all main sessions, in one list.

        A video belongs to one session per subject, so none appears twice.
        """
        return [
            row
            for ses in self._sessions(sub)
            for row in self.memorability_list_from_session(sub, ses)
        ]

    def memorability_result_per_video(self, sub: int, video_index: int):
        """
        Whether a subject remembered one video in the session that showed it.

        Reads all sessions; for many videos use
        :meth:`memorability_list_from_all_sessions` once.

        Parameters:
            sub (int): Subject number.
            video_index (int): Video index to retrieve its response.

        Returns:
            bool or None: ``True`` if remembered, ``False`` if not, ``None`` if
                          the video was not among the pictures.
        """
        for row in self.memorability_list_from_all_sessions(sub):
            if int(row["video_index"]) == int(video_index):
                return row["response"]
        return None

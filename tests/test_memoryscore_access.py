"""MemoryScoreAccess: the scanner memory task."""

import pytest

from AOTaccess.errors import DataNotFoundError
from AOTaccess.memoryscore_access import MemoryScoreAccess

PICTURES = "/experiments/pictures"
# (video, key, seconds to the key); 7 and 12 are shown in the session, 20 and 31 are lures
ANSWERS = [(12, "j", 0.8), (20, "k", 1.0), (31, "j", 1.5), (7, "k", 2.0)]


def write_session(root, sub, ses, shown, answers):
    """BIDS files of one session: one movie run and the memory task."""
    session = root / f"bids/aot/sub-{sub:03d}/ses-{ses:02d}"
    (session / "func").mkdir(parents=True)
    (session / "beh").mkdir()
    movies = ["trial_nr\tevent_type\tmovie_file"]
    movies += [f"{i + 2}\tmovie\t/x/{clip}.mp4" for i, clip in enumerate(shown)]
    stem = f"sub-{sub:03d}_ses-{ses:02d}"
    (session / f"func/{stem}_task-AOT_run-01_events.tsv").write_text("\n".join(movies) + "\n")
    (session / f"func/{stem}_task-AOT_run-01_expsettings.yml").touch()     # marks a finished run

    events = ["trial_nr\tonset\tevent_type\tphase\tresponse\tpicture_file",
              "0\t0.1\tstim\t0\t\t", "0\t5.0\tresponse\t0\tspace\t"]
    output = [",0"]
    onset = 6.0
    for i, (video, key, rt) in enumerate(answers):
        picture = f"{PICTURES}/{video:04d}_fw.png"
        events.append(f"{i + 2}\t{onset}\tpicture\t0\t\t{picture}")
        if key:
            events.append(f"{i + 2}\t{onset + rt}\tresponse\t0\t{key}\t{picture}")
        output.append(f"{picture},{key}")
        onset += rt + 0.01
    task = session / f"beh/{stem}_task-memory_run-01"
    task.with_name(task.name + "_events.tsv").write_text("\n".join(events) + "\n")
    task.with_name(task.name + "_output.csv").write_text("\n".join(output) + "\n")
    # what makes discovery see the session
    (root / f"derivatives/glmsingle/per_session/sub-{sub:03d}/ses-{ses:02d}").mkdir(parents=True)


@pytest.fixture
def dataset(tmp_path):
    write_session(tmp_path, 1, 1, ["0007_fw", "0012_rv", "0007_rv"], ANSWERS)
    write_session(tmp_path, 1, 2, ["0020_fw", "0040_fw"], [(20, "j", 0.7), (7, "k", 0.9)])
    return tmp_path


def test_trials_are_scored_against_the_videos_of_the_session(dataset):
    t = MemoryScoreAccess(root_dir=dataset).read_memory_trials(1, 1)
    assert list(t.columns) == [
        "ses", "trial_nr", "video", "direction", "key", "response", "rt", "shown", "correct"]
    assert t.video.tolist() == [12, 20, 31, 7]
    assert t.trial_nr.tolist() == [2, 3, 4, 5]
    assert set(t.direction) == {"fw"}
    assert t.key.tolist() == ["j", "k", "j", "k"]
    assert t.response.tolist() == [True, False, True, False]
    assert t.rt.tolist() == pytest.approx([0.8, 1.0, 1.5, 2.0])
    assert t.shown.tolist() == [True, False, False, True]
    assert t.correct.tolist() == [True, True, False, False]     # hit, rejection, false alarm, miss


def test_a_picture_without_an_answer_is_missing_not_wrong(tmp_path):
    write_session(tmp_path, 1, 1, ["0007_fw"], [(7, "", 0.5), (20, "k", 0.5)])
    t = MemoryScoreAccess(root_dir=tmp_path).read_memory_trials(1, 1)
    assert t.correct.isna().tolist() == [True, False]
    assert t.rt.isna().tolist() == [True, False]


def test_all_sessions_and_the_lists_built_from_them(dataset, capsys):
    memory = MemoryScoreAccess(root_dir=dataset)
    t = memory.read_memory_trials_all_sessions("sub-001")
    assert t.groupby("ses").size().to_dict() == {1: 4, 2: 2}
    # video 20 is a lure in session 1 and shown in session 2
    assert t[t.video == 20].shown.tolist() == [False, True]

    assert memory.memorability_list_from_session(1, 1) == [
        {"video_index": "0012", "response": True}, {"video_index": "0007", "response": False}]
    assert memory.memorability_list_from_all_sessions(1)[-1] == {
        "video_index": "0020", "response": True}
    assert memory.memorability_result_per_video(1, 7) is False
    assert memory.memorability_result_per_video(1, "0012") is True
    assert memory.memorability_result_per_video(1, 40) is None       # shown, not tested
    assert capsys.readouterr().out == ""


def test_missing_files_name_the_path(dataset):
    memory = MemoryScoreAccess(root_dir=dataset)
    with pytest.raises(DataNotFoundError, match="run-01_eyetrack.edf"):
        memory.read_memory_edf(1, 1)
    with pytest.raises(DataNotFoundError, match="sub-001_ses-03_task-memory_run-01_events.tsv"):
        memory.read_memory_trials(1, 3)
    with pytest.raises(DataNotFoundError, match="sub=2"):
        memory.read_memory_trials_all_sessions(2)


@pytest.mark.cluster
@pytest.mark.parametrize("sub", range(1, 9))
def test_real_sessions_are_as_the_module_docstring_says(aot_config, sub):
    memory = MemoryScoreAccess(config=aot_config)
    t = memory.read_memory_trials_all_sessions(sub)
    assert sorted(t.ses.unique()) == list(range(1, 13))
    assert set(t.direction) == {"fw"}
    assert not t.duplicated(["ses", "video"]).any()
    short = {1: range(1, 11), 2: range(1, 7)}.get(sub, ())
    for ses, rows in t.groupby("ses"):
        assert len(rows) == (180 if ses in short else 360)
        assert rows.shown.sum() == len(rows) / 2
        # the evidence for the key mapping, in every session on its own
        said_yes = rows.key == "j"
        assert said_yes[rows.shown].mean() - said_yes[~rows.shown].mean() > 0.3
        assert 0.6 < rows.correct.mean() < 1
        # the two files of the task agree
        assert rows.key.tolist() == [r["0"] for r in memory.read_memory_csv(sub, ses)]
    assert 0.7 < t.rt.median() < 1.3


@pytest.mark.cluster
def test_real_recordings(aot_config):
    memory = MemoryScoreAccess(config=aot_config)
    assert memory.read_memory_edf(1, 2).name == "sub-001_ses-02_task-memory_run-01_eyetrack.edf"
    with pytest.raises(DataNotFoundError):
        memory.read_memory_edf(1, 1)

"""Tests for the check of what the dataset holds (AOTaccess.coverage)."""

from fnmatch import fnmatchcase

import pandas as pd
import pytest

from AOTaccess import coverage as cov
from AOTaccess.config import _RELATIVE_LAYOUT, Config
from AOTaccess.release.rules import load_rules


@pytest.fixture(scope="module")
def rows():
    return cov.expected()


# ---------------------------------------------------------------------------
# the expectations
# ---------------------------------------------------------------------------

def test_expectations_do_not_look_at_the_disk(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("expected() must not read the disk")
    monkeypatch.setattr("os.scandir", refuse)
    monkeypatch.setattr("os.listdir", refuse)
    monkeypatch.setattr("os.stat", refuse)
    assert cov.expected()


def test_each_row_and_file_is_expected_once(rows):
    keys = [(r.store, r.kind, r.subject, r.session) for r in rows]
    assert len(keys) == len(set(keys))
    files = [(r.store, f) for r in rows for f in r.files]
    assert len(files) == len(set(files))
    assert not [f for _, f in files if "{" in f or "}" in f]      # templates are filled


def test_all_stores_are_covered(rows):
    assert {r.store for r in rows} == set(_RELATIVE_LAYOUT) - {"dataset"}
    for store in {r.store for r in rows} - {"videos", "pictures", "video_annotations"}:
        assert {r.subject for r in rows if r.store == store} - {None} == set(range(1, 9)), store


def test_sizes_of_the_study(rows):
    """Numbers known from the design: 8 subjects, 12 sessions of 10 runs, 2179 clips."""
    n_files = {}
    for r in rows:
        n_files[r.store, r.kind] = n_files.get((r.store, r.kind), 0) + len(r.files)
    assert n_files["glmsingle", "design"] == 960
    assert n_files["eyetracking", "runs"] == 960 * 4
    assert n_files["physio", "runs"] == 960 * 4
    assert n_files["physio", "localizer runs"] == 160 * 4
    assert n_files["bids", "BOLD"] == (960 + 80 + 20) * 5 * 2      # 20 runs of ses-pRF1p6
    # 8 subjects with 14 sessions and two second pRF sessions; 24 early ones without a direction
    assert n_files["bids", "original field maps"] == 114 * 30
    assert n_files["bids", "sbref"] == 90 * 4 + 24 * 2
    assert n_files["videos", "clips"] == 2179 * 2
    assert n_files["video_annotations", "behaviour (confidence)"] == 2179 * 2
    counted = {(r.store, r.kind, r.subject): sum(n for _, _, n in r.counted) for r in rows}
    # 360 regions in one hemisphere each; the other atlases also have masks of both together
    in_atlases = 3 * 25 + 2 * 360 + (17 + 16 + 18) + 3 * 35 + 3 * 75 + 3 * 35
    assert counted["roi", "volume 2p0mm", 1] == 2 * (8 * in_atlases + 44)       # with a sidecar
    assert counted["roi", "volume 2p0mm", 6] == 2 * (8 * in_atlases + 43)
    assert n_files["roi", "CIFTI"] == 8 * 6 * 2
    session = {r.session: len(r.files) for r in rows
               if (r.store, r.kind, r.subject) == ("glmsingle", "session maps 2p0mm", 1)}
    assert session[1] == 34 and session["fLocDur"] == 32          # no noise ceilings there


@pytest.mark.parametrize("path", [
    "sub-006/ses-05/func/sub-006_ses-05_dir-AP_part-mag_sbref.nii.gz",
    "sub-001/ses-05/func/sub-001_ses-05_part-mag_sbref.nii.gz",
    "sub-006/ses-05/fmap/sub-006_ses-05_dir-PA_rec-original_run-06_part-phase_epi.nii.gz",
    "sub-006/ses-05/fmap/sub-006_ses-05_rec-original_run-03_part-mag_phasediff.nii.gz",
    "sub-006/ses-fLocDur/func/sub-006_ses-fLocDur_task-fLoc_run-05_fix_events.tsv",
    "sub-006/ses-fLocDur/func/sub-006_ses-fLocDur_task-Dur_run-05_metadata.json",
    "sub-007/ses-pRF1p6/func/sub-007_ses-pRF1p6_task-pRF_run-10_apertures.h5",
    "sub-006/mri/T2.mgz",
    "sub-006/stats/lh.aparc.stats",
    "sub-006/cifti/atlas-fs_aparc_dk/sub-006_space-fsLR_den-170k_atlas-fs_aparc_dk_dlabel.nii",
    "sub-006/mni_volume/atlas-fs_aseg/res-1p6mm/cons-labels/"
    "sub-006_space-MNI152NLin6Asym_atlas-fs_aseg_res-1p6mm_cons-labels_dseg.nii.gz",
    "group/fsaverage/atlas-wang_2015/group_space-fsaverage_atlas-wang_2015_hemi-L_mpm.annot",
    "sub-006/qc/atlas-wang_2015_on-sub-006.png",
    "index.tsv",
    "2179_rv.mp4/behavior_sdt_confidence/behavior_sdt_confidence.yaml",
    "manifest/behavior_sdt_confidence.tsv",
    "manifest/behavior_sdt_confidence.yml",
])
def test_kinds_that_were_forgotten_once(rows, path):
    assert [r for r in rows if path in r.files]


def test_aborted_runs_are_not_expected(rows):
    names = [f for r in rows if r.store == "bids" for f in r.files]
    assert not [f for f in names if "_run-55_" in f or "_run-66_" in f or "_run-11_" in f]


def test_expected_files_are_published(rows):
    """What the dataset should hold and what the rules publish must agree."""
    rules = load_rules()
    wrong = [f for r in rows for f in r.files
             if getattr(rules.match(r.store, f), "action", None) != "publish"]
    assert wrong == []


def test_known_gaps_are_about_expected_files(rows):
    """A typing mistake in a known gap would make it useless without notice."""
    for gap in cov.KNOWN_GAPS:
        hits = [f for r in rows
                if (r.store, r.subject, r.session) == (gap.store, gap.subject, gap.session)
                and fnmatchcase(r.kind, gap.kind)
                for f in r.files if fnmatchcase(f.split("/")[-1], gap.files)]
        assert hits, gap


def test_only_the_standard_behaviour_tables_may_be_absent():
    """Not those with confidence, whose names begin in the same way."""
    row = next(r for r in cov.expected() if (r.store, r.kind) == ("video_annotations", "tables"))
    absent = {f for f in row.files if cov._known_gap(row, f.split("/")[-1])}
    assert absent == {"manifest/behavior_sdt.tsv", "manifest/behavior_sdt.yml"}


def test_known_entries_cover_the_stores():
    stores = {store for store, _ in cov.KNOWN_ENTRIES}
    assert stores == set(_RELATIVE_LAYOUT) - {"videos", "pictures"}      # only clips in there


# ---------------------------------------------------------------------------
# a synthetic dataset
# ---------------------------------------------------------------------------

@pytest.fixture
def root(tmp_path, rows):
    """The complete eye-tracking store, transforms and raw physiology of sub-001."""
    for row in rows:
        if row.subject == 1 and (
                row.store in ("eyetracking", "transforms") or (row.store, row.kind) == ("bids", "physiology")):
            store = tmp_path / _RELATIVE_LAYOUT[row.store]
            for file in row.files:
                (store / file).parent.mkdir(parents=True, exist_ok=True)
                (store / file).write_text("x")
            for folder, ending, n in row.counted:
                if row.kind.startswith("motion"):
                    n = 0                                  # tested separately
                (store / folder).mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    (store / folder / f"{i:04d}{ending}").write_text("x")
    return tmp_path


def _table(root, store):
    table = cov.coverage(root_dir=root, stores=[store], subjects=[1])
    return table.set_index(["kind", "session"])


def test_complete_store_has_no_gaps(root):
    table = cov.coverage(root_dir=root, stores=["eyetracking"], subjects=[1])
    assert list(table.columns) == ["store", "kind", "subject", "session", "n_expected",
                                   "n_found", "status", "missing", "reason"]
    assert len(table) == 12 and (table.status == "ok").all()
    assert (table.n_found == 40).all() and (table.n_expected == 40).all()


def test_missing_and_empty_files_are_gaps(root):
    folder = root / "derivatives/eyetracking/sub-001/ses-03"
    (folder / "sub-001_ses-03_task-AOT_run-04_desc-events_eyetrack.tsv").unlink()
    (folder / "sub-001_ses-03_task-AOT_run-05_desc-events_eyetrack.tsv").write_text("")
    row = _table(root, "eyetracking").loc[("runs", 3)]
    assert (row.status, row.n_found, row.n_expected) == ("gap", 38, 40)
    assert row.missing == [
        "sub-001/ses-03/sub-001_ses-03_task-AOT_run-04_desc-events_eyetrack.tsv",
        "sub-001/ses-03/sub-001_ses-03_task-AOT_run-05_desc-events_eyetrack.tsv (empty)",
    ]


def test_rows_without_a_session_do_not_change_the_numbers(root):
    (root / "derivatives/eyetracking/sub-001/ses-09/"
     "sub-001_ses-09_task-AOT_run-02_desc-qc_eyetrack.json").unlink()
    table = cov.coverage(root_dir=root, stores=["eyetracking"])       # with the tables of the store
    assert set(table.session) == {None, *range(1, 13)}
    assert "eyetracking, runs sub-001 ses-09: 39 of 40 files" in cov.format_gaps(table)


def test_missing_store_is_a_gap_not_an_error(tmp_path):
    table = cov.coverage(root_dir=tmp_path, stores=["eyetracking"], subjects=[1])
    assert (table.status == "gap").all() and (table.n_found == 0).all()


def test_known_gap_covers_only_its_files(root, monkeypatch):
    gap = cov.KnownGap("eyetracking", "runs", 1, 3, "*_run-04_*", "lost")
    monkeypatch.setattr(cov, "KNOWN_GAPS", (gap,))
    folder = root / "derivatives/eyetracking/sub-001/ses-03"
    (folder / "sub-001_ses-03_task-AOT_run-04_desc-events_eyetrack.tsv").unlink()
    row = _table(root, "eyetracking").loc[("runs", 3)]
    assert (row.status, row.reason) == ("known gap", "lost")
    (folder / "sub-001_ses-03_task-AOT_run-05_desc-events_eyetrack.tsv").unlink()
    assert _table(root, "eyetracking").loc[("runs", 3)].status == "gap"


def test_counted_files(root):
    table = _table(root, "transforms")
    assert table.loc[("distortion", 1)].status == "ok"
    row = table.loc[("motion", 1)]
    assert (row.status, row.n_expected, row.n_found) == ("gap", 3700, 0)
    assert row.missing == ["sub-001/ses-01/func/moco/*.mat (0 files instead of 3700)"]


def test_physiology_names_may_differ_in_case(root):
    folder = root / "bids/aot/sub-001/ses-01/func"
    name = "sub-001_ses-01_task-AOT_run-01_scanphyslog.log"
    (folder / name).rename(folder / name.replace("AOT", "aot"))
    assert _table(root, "bids").loc[("physiology", 1)].status == "ok"


def test_unknown_entries(root):
    config = Config(root_dir=root)
    assert cov.unknown_entries(config=config) == []
    (root / "derivatives/new_store").mkdir()
    (root / "derivatives/eyetracking/sub-009").mkdir()
    (root / "bids/aot/sub-001/ses-13").mkdir()
    (root / "bids/aot/sub-066").mkdir()                    # a pilot, known
    (root / "bids/aot/.DS_Store").write_text("")           # hidden files are no data
    unknown = cov.unknown_entries(config=config)
    assert sorted(unknown) == sorted(str(root / p) for p in (
        "derivatives/new_store", "derivatives/eyetracking/sub-009", "bids/aot/sub-001/ses-13"))
    assert "rules.yml" in cov.format_unknown(unknown)
    assert cov.unknown_entries(config=config, stores=["eyetracking"]) == [
        str(root / "derivatives/eyetracking/sub-009")]


def test_resampled_7t_maps_are_known(tmp_path):
    store = tmp_path / _RELATIVE_LAYOUT["anatomy_7t"]
    for folder in ("T1", "res-2p0mm", "res-1p25mm", "fsnative"):
        (store / "sub-001" / folder).mkdir(parents=True)
    (store / "README.md").write_text("x")
    assert cov.unknown_entries(root_dir=tmp_path, stores=["anatomy_7t"]) == []


def test_command(root, tmp_path_factory, capsys):
    csv = tmp_path_factory.mktemp("out") / "table.csv"
    args = ["--root", str(root), "--store", "eyetracking", "--sub", "1", "--csv", str(csv)]
    assert cov.main(args) == 0
    out = capsys.readouterr().out
    assert "No new gaps." in out and cov.NOT_CHECKED in out
    assert len(pd.read_csv(csv)) == 12
    next((root / "derivatives/eyetracking/sub-001/ses-02").glob("*run-07*samples*")).unlink()
    assert cov.main(args) == 1
    out = capsys.readouterr().out
    assert "eyetracking, runs sub-001 ses-02: 39 of 40 files" in out
    assert "sub-001_ses-02_task-AOT_run-07_desc-samples_eyetrack.h5" in out


def test_command_for_the_top_folders_only(root, capsys):
    assert cov.main(["--root", str(root), "--store", "dataset"]) == 0
    (root / "new_folder").mkdir()
    assert cov.main(["--root", str(root), "--store", "dataset"]) == 1
    assert str(root / "new_folder") in capsys.readouterr().out


def test_command_refuses_an_unknown_store(tmp_path, capsys):
    assert cov.main(["--root", str(tmp_path), "--store", "nothing"]) == 2
    assert "nothing" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# the real dataset
# ---------------------------------------------------------------------------

@pytest.mark.cluster
def test_dataset_has_no_new_gaps(aot_config):
    gaps = cov.format_gaps(cov.coverage(config=aot_config))
    assert not gaps, (
        f"\nExpected files are missing:\n{gaps}\n"
        "If this is understood, add it with the reason to KNOWN_GAPS in AOTaccess/coverage.py.")


@pytest.mark.cluster
def test_dataset_has_no_unknown_entries(aot_config):
    unknown = cov.format_unknown(cov.unknown_entries(config=aot_config))
    assert not unknown, f"\nNobody described these files or folders:\n{unknown}"

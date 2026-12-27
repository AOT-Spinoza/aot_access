"""Tests for the cross-video annotations manifest + per-video readers."""

import warnings

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from AOTaccess.stimulus_info_access import StimuliInfoAccess
from AOTaccess.errors import DataNotFoundError
from AOTaccess.trial_data import _parse_source


@pytest.fixture
def stim(aot_config):
    return StimuliInfoAccess(config=aot_config)


@pytest.mark.cluster
def test_online_behavior_table_full(stim):
    df = stim.read_online_behavior_table()
    # Schema documented by the dataset authors
    expected_cols = {
        "name", "source_id", "direction", "stimulus_id", "n_views",
        "identifiability_score", "identifiability_score_ci_lo",
        "identifiability_score_ci_hi",
        "direction_accuracy_raw", "direction_accuracy_weighted",
        "mean_confidence", "mean_direction_rt_ms",
        "identifiability_decile", "yaml_path",
    }
    assert set(df.columns) == expected_cols
    # ~2179 unique stimuli × 2 directions = ~4358 rows
    assert len(df) > 4000
    assert df.direction.isin({"forward", "backward"}).all()


@pytest.mark.cluster
def test_online_behavior_table_filtered(stim):
    rows = stim.read_online_behavior_table(video=1)
    # one row per direction for this video
    assert len(rows) == 2
    assert set(rows.direction) == {"forward", "backward"}

    fw = stim.read_online_behavior_table(video=1, direction="fw")
    assert len(fw) == 1
    assert fw.iloc[0]["name"] == "0001_fw"


@pytest.mark.cluster
def test_video_behavior_yaml(stim):
    detail = stim.read_video_behavior(1, "fw")
    assert detail["video"]["name"] == "0001_fw"
    assert "summary" in detail
    assert "responses" in detail and len(detail["responses"]) > 0
    # one row of responses has the expected per-subject fields
    r0 = detail["responses"][0]
    for key in (
        "subject", "response_direction", "correct", "confidence",
        "direction_rt_ms", "subject_quality_weight", "subject_included",
    ):
        assert key in r0


@pytest.mark.cluster
def test_qwen_description_metadata(stim):
    meta = stim.read_qwen_description_meta()
    assert meta["annotation_type"] == "qwen_description"
    assert "model" in meta
    assert meta["generation"]["language"] == "English"


@pytest.mark.cluster
def test_qwen_embedding_metadata(stim):
    meta = stim.read_qwen_embedding_meta()
    assert meta["annotation_type"] == "qwen_embedding"
    assert meta["generation"]["embedding_dimensions"] == 2048


@pytest.mark.cluster
def test_moten_filter_info_16_and_32(stim):
    info16 = stim.read_moten_filter_info(16)
    info32 = stim.read_moten_filter_info(32)
    # The advertised filter count matches the channel axis of the .npy.
    # YAML internal consistency.
    assert info16["meta"]["n_filters"] == len(info16["filters"])
    assert info32["meta"]["n_filters"] == len(info32["filters"])
    assert info32["meta"]["n_filters"] > info16["meta"]["n_filters"]
    # The motion-energy NPY's channel count may be smaller than the
    # filter-bank size (e.g. DC filters dropped) — just confirm the file
    # itself is loadable and 2-D (timepoints, channels).
    feats = stim.read_motion_energy_features(1, direction="fw", highest_freq=16)
    assert feats.ndim == 2 and feats.shape[1] > 0


def test_moten_filter_info_rejects_bad_freq(synthetic_localizers):
    # Pure-unit: validation runs before any disk access.
    stim = StimuliInfoAccess()
    with pytest.raises(ValueError):
        stim.read_moten_filter_info(8)


@pytest.mark.parametrize("reader", [
    "read_qwen_description", "read_qwen_embedding", "read_sbert_embeddings",
    "read_semantic_segmentation", "read_action_detection", "read_action_classification",
    "read_captioning", "read_depth_estimation", "read_keypoint_detection",
    "read_instance_segmentation", "read_object_detection", "read_video_behavior",
    "read_video_behavior_sdt", "read_video_behavior_sdt_confidence",
])
def test_missing_annotation_names_the_path(tmp_path, reader):
    stim = StimuliInfoAccess(root_dir=tmp_path)
    with pytest.raises(DataNotFoundError, match="0012_rv.mp4"):
        getattr(stim, reader)(12, "rv")


@pytest.mark.parametrize("video", [973.0, np.int64(973), np.float32(973), "973"])
def test_videos_may_be_numbers_from_a_table(tmp_path, video):
    """The video column of the trial table holds floats."""
    stim = StimuliInfoAccess(root_dir=tmp_path)
    assert stim.get_video_path(video, "rv").name == "0973_rv.mp4"
    assert stim.get_picture_path(video).name == "0973_fw.png"
    clip = stim.get_video_annotation_dir(973)
    for folder, name in (("qwen_description", "0973_fw.txt"), ("motion_energy/display", "0973_fw.h5"),
                         ("semantic_segmentation/FCN_ResNet101", "0973_fw_FCN_ResNet101.hdf5")):
        (clip / folder).mkdir(parents=True)
        if name.endswith("txt"):
            (clip / folder / name).write_text("a dog")
            continue
        with h5py.File(clip / folder / name, "w") as f:
            f["motion_energy" if name.endswith("h5") else "frame_0"] = np.ones((2, 3))
    assert stim.read_qwen_description(video) == "a dog"
    assert stim.read_motion_energy_features(video).shape == (2, 3)
    assert stim.read_semantic_segmentation(video).shape == (1, 2, 3)
    assert "motion_energy" in stim.available_annotations(video)


def test_detections_leave_out_frames_and_clips_without_any(tmp_path):
    """The three ways in which the files say that nothing was detected."""
    clip = tmp_path / "derivatives/stimuli/annotations/0012_rv.mp4"
    action = clip / "action_detection/slowfast_r50_detection"
    keypoints = clip / "keypoints/KeypointRCNN_ResNet50"
    for folder in (action, keypoints):
        folder.mkdir(parents=True)
    with h5py.File(action / "0012_rv_slowfast_r50_detection.hdf5", "w") as f:
        for frame in (10, 2):
            f[f"{frame}/boxes"] = np.full((1, 4), frame)
            f[f"{frame}/max_classes"] = np.array(["sit"], dtype=object)
        f["0/empty"] = np.empty(0)
        f["1/boxes"] = np.empty(0)
    (keypoints / "0012_rv_KeypointRCNN_ResNet50.txt").write_text("No keypoints detected in video")

    stim = StimuliInfoAccess(root_dir=tmp_path)
    frames = stim.read_action_detection(12, "rv")
    assert list(frames) == [2, 10]
    assert frames[10]["boxes"].tolist() == [[10] * 4]
    assert frames[10]["max_classes"].tolist() == ["sit"]
    assert stim.read_keypoint_detection(12, "rv") == {}
    with pytest.raises(DataNotFoundError, match="0012_rv_fasterrcnn"):
        stim.read_object_detection(12, "rv")


@pytest.mark.cluster
@pytest.mark.parametrize("video, direction, n_frames", [(1, "fw", 60), (259, "fw", 61)])
def test_real_annotation_arrays(stim, video, direction, n_frames):
    classes = stim.read_semantic_segmentation(video, direction)
    assert classes.shape == (n_frames, 520, 924)
    assert classes.min() == 0 and 0 < classes.max() <= 20
    depth = stim.read_depth_estimation(video, direction)
    assert depth.shape == (n_frames, 384, 672) and depth.std() > 1


@pytest.mark.cluster
def test_real_detections(stim):
    """Clip 0259_fw shows people; the models agree on where, clip 1516_rv shows none."""
    actions = stim.read_action_detection(259, "fw")
    keypoints = stim.read_keypoint_detection(259, "fw")
    objects = stim.read_object_detection(259, "fw")
    instances = stim.read_instance_segmentation(259, "fw")
    assert len(actions) == 60 and len(keypoints) == len(objects) == len(instances) == 59
    n = len(keypoints[30]["ids"])
    assert keypoints[30]["keypoints"].shape == (n, 17, 3)
    assert "sit" in actions[30]["max_classes"]
    assert (objects[30]["boxes"].max(axis=0) <= [1920, 1080, 1920, 1080]).all()
    numbers = set(instances[30]["instance_labels"][:, 0]) | {0}
    assert set(np.unique(instances[30]["instance_map"])) <= numbers
    x1, y1, x2, y2 = actions[30]["boxes"].astype(int)[0]
    assert (instances[30]["instance_map"][y1:y2, x1:x2] > 0).mean() > 0.3
    for reader in ("action_detection", "keypoint_detection", "object_detection", "instance_segmentation"):
        assert getattr(stim, f"read_{reader}")(1516, "rv") == {}


@pytest.mark.cluster
def test_available_annotations(stim):
    kinds = stim.available_annotations(1, "fw")
    # behavior is the newly added one; all earlier kinds remain
    expected = {
        "action_classification", "action_detection", "behavior", "behavior_sdt",
        "behavior_sdt_confidence", "captioning", "depth_estimation", "instance_segmentation", "keypoints",
        "motion_energy",
        "object_detection", "qwen_description", "qwen_embedding",
        "sbert_embeddings", "semantic_segmentation",
    }
    assert expected.issubset(set(kinds))


@pytest.mark.cluster
def test_missing_video_behavior_raises(stim):
    with pytest.raises(DataNotFoundError):
        stim.read_video_behavior(99999, "fw")


# ---------------------------------------------------------------------------
# behavior_sdt: per-source SDT decomposition (per-video YAML + condensed table)
# ---------------------------------------------------------------------------

BEHAVIOR_SDT_YAML_KEYS = {
    "schema_version", "annotation_type", "generated_utc", "producer",
    "video", "conventions", "render", "source", "corpus_context",
}

BEHAVIOR_SDT_TABLE_COLUMNS = {
    "source_id", "n_views_fw", "n_views_bw", "k_fw", "k_bw",
    "F_raw", "B_raw", "F_weighted", "B_weighted", "F_corr", "B_corr",
    "zF", "zB", "dprime", "c", "log_prior_odds_ideal", "accuracy",
    "forward_rate", "conf_fw", "conf_bw", "rt_fw_ms", "rt_bw_ms",
    "stimulus_id_fw", "stimulus_id_bw", "inspection_set",
    "n_views_fw_all_observers", "n_views_bw_all_observers",
    "dprime_all_observers", "c_all_observers", "yaml_path",
}


@pytest.mark.cluster
def test_video_behavior_sdt_yaml(stim):
    fw = stim.read_video_behavior_sdt(1, "fw")
    assert set(fw) == BEHAVIOR_SDT_YAML_KEYS
    assert fw["annotation_type"] == "behavior_sdt"
    assert fw["video"]["name"] == "0001_fw"
    assert fw["video"]["direction"] == "forward"
    for key in ("dprime", "c", "accuracy", "forward_rate", "inspection_set"):
        assert key in fw["source"]
    # The render block is this render's own slice of the source counts.
    assert fw["render"]["n_views"] == fw["source"]["n_views_fw"]
    # The source block is the pair decomposition: identical in both renders,
    # as is the corpus context.
    rv = stim.read_video_behavior_sdt(1, "rv")
    assert rv["video"]["name"] == "0001_rv"
    assert rv["video"]["direction"] == "backward"
    assert rv["source"] == fw["source"]
    assert rv["corpus_context"] == fw["corpus_context"]
    assert rv["render"]["n_views"] == fw["source"]["n_views_bw"]


@pytest.mark.cluster
def test_missing_video_behavior_sdt_raises(stim):
    with pytest.raises(DataNotFoundError) as ei:
        stim.read_video_behavior_sdt(99999, "fw")
    assert "99999" in str(ei.value)
    assert "behavior_sdt.yaml" in str(ei.value)


def _skip_unless_in_manifest(stim, name):
    """The behavior_sdt manifest entries are staged by the producer until
    the annotations manifest folder is writable; skip, don't fail."""
    path = stim.annotations_manifest_dir() / name
    if not path.exists():
        pytest.skip(f"not merged into the annotations manifest yet: {path}")


@pytest.mark.cluster
def test_behavior_sdt_table_full(stim):
    _skip_unless_in_manifest(stim, "behavior_sdt.tsv")
    df = stim.read_behavior_sdt_table()
    assert set(df.columns) == BEHAVIOR_SDT_TABLE_COLUMNS
    # one row per SOURCE (~2179), not per render
    assert df.source_id.is_unique
    assert 2000 < len(df) < 3000
    # "none" is the unflagged label, not a missing value
    assert df.inspection_set.notna().all()
    assert (df.inspection_set == "none").any()
    # yaml_path is relative to the annotations root and resolves
    assert (stim.video_annotation_dir / df.yaml_path.iloc[0]).exists()


@pytest.mark.cluster
def test_behavior_sdt_table_row_matches_yaml(stim):
    _skip_unless_in_manifest(stim, "behavior_sdt.tsv")
    rows = stim.read_behavior_sdt_table(video=1)
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row.yaml_path == "0001_fw.mp4/behavior_sdt/behavior_sdt.yaml"
    source = stim.read_video_behavior_sdt(1, "fw")["source"]
    for key in ("n_views_fw", "n_views_bw", "dprime", "c", "accuracy"):
        assert row[key] == pytest.approx(source[key])


@pytest.mark.cluster
def test_behavior_sdt_meta(stim):
    _skip_unless_in_manifest(stim, "behavior_sdt.yml")
    meta = stim.read_behavior_sdt_meta()
    assert meta["annotation_type"] == "behavior_sdt"
    assert set(meta["file_structure"]["top_level_keys"]) == BEHAVIOR_SDT_YAML_KEYS
    assert meta["generation"]["condensed_table"].startswith("manifest/behavior_sdt.tsv")


@pytest.fixture
def synthetic_behavior_sdt(tmp_path):
    """A minimal annotations tree in Config's root_dir layout: a two-source
    condensed table + description in ``manifest/`` and the 0001_fw YAML.
    Values are those of the real source 0001 (screened observers)."""
    ann = tmp_path / "derivatives" / "stimuli" / "annotations"
    manifest = ann / "manifest"
    manifest.mkdir(parents=True)
    rows = []
    for sid, dprime, c, label in ((1, 1.225, -0.104, "none"),
                                  (2, 0.1098, -1.2968, "inverted")):
        rows.append({
            "source_id": f"{sid:04d}",  # zero-padded on disk, as in the real table
            "n_views_fw": 18, "n_views_bw": 17, "k_fw": 14, "k_bw": 12,
            "F_raw": 0.7778, "B_raw": 0.7059,
            "F_weighted": 0.7521, "B_weighted": 0.6659,
            "F_corr": 0.7632, "B_corr": 0.6944, "zF": 0.7165, "zB": 0.5085,
            "dprime": dprime, "c": c, "log_prior_odds_ideal": -c * dprime,
            "accuracy": 0.7418, "forward_rate": 0.5359,
            "conf_fw": 4.2778, "conf_bw": 4.0,
            "rt_fw_ms": 857.7778, "rt_bw_ms": 1194.2353,
            "stimulus_id_fw": "fbce2ec89b7f1fde",
            "stimulus_id_bw": "d72420cf2a78cdca",
            "inspection_set": label,
            "n_views_fw_all_observers": 20, "n_views_bw_all_observers": 19,
            "dprime_all_observers": 1.2454, "c_all_observers": -0.1689,
            "yaml_path": f"{sid:04d}_fw.mp4/behavior_sdt/behavior_sdt.yaml",
        })
    pd.DataFrame(rows).to_csv(manifest / "behavior_sdt.tsv", sep="\t", index=False)
    (manifest / "behavior_sdt.yml").write_text(
        yaml.safe_dump({"annotation_type": "behavior_sdt", "schema_version": 1})
    )
    video = ann / "0001_fw.mp4" / "behavior_sdt"
    video.mkdir(parents=True)
    record = {
        "schema_version": 1,
        "annotation_type": "behavior_sdt",
        "video": {"name": "0001_fw", "source_id": "0001", "direction": "forward"},
        "render": {"n_views": 18},
        "source": {"n_views_fw": 18, "n_views_bw": 17, "dprime": 1.225, "c": -0.104},
        "corpus_context": {"n_sources": 2},
    }
    (video / "behavior_sdt.yaml").write_text(yaml.safe_dump(record))
    return tmp_path


def test_behavior_sdt_table_synthetic(synthetic_behavior_sdt):
    """Pure-unit: parsing, filtering and caching need no cluster."""
    stim = StimuliInfoAccess(root_dir=synthetic_behavior_sdt)
    df = stim.read_behavior_sdt_table()
    assert set(df.columns) == BEHAVIOR_SDT_TABLE_COLUMNS
    # zero-padded ids parse as ints, like online_behavior.tsv
    assert list(df.source_id) == [1, 2]
    # "none" is a label; it must not be read as NaN
    assert list(df.inspection_set) == ["none", "inverted"]
    one = stim.read_behavior_sdt_table(video=1)
    assert len(one) == 1 and list(one.index) == [0]
    assert one.iloc[0].dprime == pytest.approx(1.225)
    assert one.iloc[0].yaml_path == "0001_fw.mp4/behavior_sdt/behavior_sdt.yaml"
    assert stim.read_behavior_sdt_table(video=3).empty
    # cached after the first load: removing the file changes nothing
    (stim.annotations_manifest_dir() / "behavior_sdt.tsv").unlink()
    assert len(stim.read_behavior_sdt_table()) == 2


def test_video_behavior_sdt_synthetic(synthetic_behavior_sdt):
    stim = StimuliInfoAccess(root_dir=synthetic_behavior_sdt)
    record = stim.read_video_behavior_sdt(1, "fw")
    assert record["video"]["name"] == "0001_fw"
    assert record["source"]["dprime"] == pytest.approx(1.225)
    with pytest.raises(DataNotFoundError) as ei:
        stim.read_video_behavior_sdt(1, "rv")
    assert "0001_rv.mp4" in str(ei.value)
    assert stim.read_behavior_sdt_meta()["annotation_type"] == "behavior_sdt"


def test_behavior_sdt_manifest_missing_raises(tmp_path):
    """Until the producer's staged manifest entries are merged, both
    manifest readers raise DataNotFoundError naming the missing file."""
    stim = StimuliInfoAccess(root_dir=tmp_path)
    with pytest.raises(DataNotFoundError) as ei:
        stim.read_behavior_sdt_table()
    assert "behavior_sdt.tsv" in str(ei.value)
    with pytest.raises(DataNotFoundError) as ei:
        stim.read_behavior_sdt_meta()
    assert "behavior_sdt.yml" in str(ei.value)


# ---------------------------------------------------------------------------
# behavior_sdt_confidence: the same judgements with the confidence ratings
# ---------------------------------------------------------------------------

# More fields may be added to the last three blocks, so test for "at least".
CONFIDENCE_YAML_KEYS = BEHAVIOR_SDT_YAML_KEYS | {"measure"}
CONFIDENCE_RENDER = {"n_views", "mean_confidence", "evidence", "evidence_sd"}
CONFIDENCE_SOURCE = {
    "n_views_fw", "n_views_bw", "evidence_fw", "evidence_bw", "evidence_fw_sd", "evidence_bw_sd",
    "dprime_conf", "c_conf", "dprime_conf_sd", "c_conf_sd", "dprime_c_conf_corr", "at_ceiling",
    "sureness", "sureness_sd",
}
CONFIDENCE_CONTEXT = {"n_sources", "n_observers", "reliability_between_observers", "corr_with_standard"}
CONFIDENCE_TABLE_COLUMNS = CONFIDENCE_SOURCE | {
    "source_id", "stimulus_id_fw", "stimulus_id_bw", "yaml_path"}


def _check_confidence_pair(fw, rv):
    """What must hold for the two files of any clip."""
    for record, direction, side in ((fw, "forward", "fw"), (rv, "backward", "bw")):
        assert CONFIDENCE_YAML_KEYS <= set(record)
        assert record["schema_version"] == 1
        assert record["annotation_type"] == "behavior_sdt_confidence"
        assert {"name", "version", "description"} <= set(record["measure"])
        assert record["video"]["direction"] == direction
        render, source = record["render"], record["source"]
        assert CONFIDENCE_RENDER <= set(render)
        assert CONFIDENCE_SOURCE <= set(source)
        context = record["corpus_context"]
        assert CONFIDENCE_CONTEXT <= set(context)
        assert {"dprime_conf", "c_conf"} <= set(context["reliability_between_observers"])
        assert {"dprime", "c"} <= set(context["corr_with_standard"])
        # the render block is this direction's side of the source block
        assert render["n_views"] == source[f"n_views_{side}"]
        assert render["evidence"] == pytest.approx(source[f"evidence_{side}"])
        assert render["evidence_sd"] == pytest.approx(source[f"evidence_{side}_sd"])
        assert 1 <= render["mean_confidence"] <= 5
        # sensitivity and criterion follow from the two evidences, all rounded to 4 decimals
        forward, backward = source["evidence_fw"], source["evidence_bw"]
        assert source["dprime_conf"] == pytest.approx(backward - forward, abs=2e-3)
        assert source["c_conf"] == pytest.approx((backward + forward) / 2, abs=2e-3)
        assert source["at_ceiling"] is (source["dprime_conf"] > 4.5)
        assert CONFIDENCE_RENDER | CONFIDENCE_SOURCE <= set(record["conventions"])   # each explained
        # never under the names of the standard values, which are other numbers
        assert not {"dprime", "c"} & set(source)
    assert fw["source"] == rv["source"]
    assert fw["corpus_context"] == rv["corpus_context"]


@pytest.fixture
def synthetic_confidence(tmp_path):
    """Both files of clip 1 and a table of two clips. All values are invented."""
    ann = tmp_path / "derivatives/stimuli/annotations"
    (ann / "manifest").mkdir(parents=True)
    source = {
        "n_views_fw": 20, "n_views_bw": 10, "evidence_fw": -1.5004, "evidence_bw": 0.5,
        "evidence_fw_sd": 0.2, "evidence_bw_sd": 0.3, "dprime_conf": 2.0004, "c_conf": -0.5002,
        "dprime_conf_sd": 0.36, "c_conf_sd": 0.18, "dprime_c_conf_corr": 0.1, "at_ceiling": False,
        "sureness": 0.05, "sureness_sd": 0.1,
    }
    for name, direction, side in (("0001_fw", "forward", "fw"), ("0001_rv", "backward", "bw")):
        record = {
            "schema_version": 1, "annotation_type": "behavior_sdt_confidence",
            "generated_utc": "2000-01-01T00:00:00+00:00", "producer": {"package": "invented"},
            "measure": {"name": "invented", "version": 1, "description": "invented"},
            "video": {"name": name, "source_id": "0001", "direction": direction},
            "conventions": dict.fromkeys(CONFIDENCE_RENDER | CONFIDENCE_SOURCE, "invented"),
            "render": {"n_views": source[f"n_views_{side}"], "mean_confidence": 3.0,
                       "evidence": source[f"evidence_{side}"],
                       "evidence_sd": source[f"evidence_{side}_sd"], "a_later_field": 1},
            "source": source,
            "corpus_context": {
                "n_sources": 2, "n_observers": 30,
                "reliability_between_observers": {"dprime_conf": 0.5, "c_conf": 0.5},
                "corr_with_standard": {"dprime": 0.5, "c": 0.5}},
        }
        folder = ann / f"{name}.mp4/behavior_sdt_confidence"
        folder.mkdir(parents=True)
        (folder / "behavior_sdt_confidence.yaml").write_text(yaml.safe_dump(record))
    rows = [{"source_id": f"{video:04d}", **source, "at_ceiling": ceiling,
             "stimulus_id_fw": "0123456789012345", "stimulus_id_bw": "12345678901234e5",
             "yaml_path": f"{video:04d}_fw.mp4/behavior_sdt_confidence/behavior_sdt_confidence.yaml"}
            for video, ceiling in ((1, False), (2, True))]
    pd.DataFrame(rows).to_csv(ann / "manifest/behavior_sdt_confidence.tsv", sep="\t", index=False)
    (ann / "manifest/behavior_sdt_confidence.yml").write_text(
        yaml.safe_dump({"annotation_type": "behavior_sdt_confidence"}))
    return tmp_path


def test_confidence_files_synthetic(synthetic_confidence):
    stim = StimuliInfoAccess(root_dir=synthetic_confidence)
    fw = stim.read_video_behavior_sdt_confidence(1)
    _check_confidence_pair(fw, stim.read_video_behavior_sdt_confidence(1.0, "rv"))
    assert fw["video"]["name"] == "0001_fw"                    # forward is the default
    assert fw["render"]["a_later_field"] == 1                  # new fields are passed on


def test_confidence_table_synthetic(synthetic_confidence):
    stim = StimuliInfoAccess(root_dir=synthetic_confidence)
    df = stim.read_behavior_sdt_confidence_table()
    assert set(df.columns) == CONFIDENCE_TABLE_COLUMNS
    assert df.source_id.tolist() == ["0001", "0002"]           # text, with the zeros
    assert df.stimulus_id_fw[0] == "0123456789012345"          # may look like a number
    assert df.stimulus_id_bw[0] == "12345678901234e5"
    assert df.at_ceiling.dtype == bool and df.at_ceiling.tolist() == [False, True]
    for video in (2, 2.0, np.int64(2), "2", "0002"):
        one = stim.read_behavior_sdt_confidence_table(video=video)
        assert one.index.tolist() == [0] and one.source_id.tolist() == ["0002"]
    assert stim.read_behavior_sdt_confidence_table(video=3).empty
    for wrong, error in (([1, 2], TypeError), ("0001_fw", ValueError)):
        with pytest.raises(error):                             # not an empty table
            stim.read_behavior_sdt_confidence_table(video=wrong)
    df["dprime_conf"] = 0.0                                    # the caller's copy
    path = stim.annotations_manifest_dir() / "behavior_sdt_confidence.tsv"
    path.unlink()                                              # read once, then from memory
    assert stim.read_behavior_sdt_confidence_table().dprime_conf.tolist() == [2.0004, 2.0004]
    assert stim.read_behavior_sdt_confidence_meta()["annotation_type"] == "behavior_sdt_confidence"


def test_confidence_and_standard_tables_are_kept_apart(synthetic_confidence):
    stim = StimuliInfoAccess(root_dir=synthetic_confidence)
    stim.read_behavior_sdt_confidence_table()
    with pytest.raises(DataNotFoundError, match="behavior_sdt.tsv"):
        stim.read_behavior_sdt_table()
    with pytest.raises(DataNotFoundError, match="behavior_sdt.yaml"):
        stim.read_video_behavior_sdt(1)


def test_missing_confidence_files_name_the_full_path(tmp_path):
    stim = StimuliInfoAccess(root_dir=tmp_path)
    ann = tmp_path / "derivatives/stimuli/annotations"
    for read, path in (
        (lambda: stim.read_video_behavior_sdt_confidence(12, "rv"),
         ann / "0012_rv.mp4/behavior_sdt_confidence/behavior_sdt_confidence.yaml"),
        (stim.read_behavior_sdt_confidence_table, ann / "manifest/behavior_sdt_confidence.tsv"),
        (stim.read_behavior_sdt_confidence_meta, ann / "manifest/behavior_sdt_confidence.yml"),
    ):
        with pytest.raises(DataNotFoundError) as error:
            read()
        assert str(path) in str(error.value)


@pytest.mark.cluster
@pytest.mark.parametrize("video", [1, 2, 547, 1000, 2179])
def test_real_confidence_files(stim, video):
    fw = stim.read_video_behavior_sdt_confidence(video, "fw")
    rv = stim.read_video_behavior_sdt_confidence(video, "rv")
    _check_confidence_pair(fw, rv)
    for record, name in ((fw, f"{video:04d}_fw"), (rv, f"{video:04d}_rv")):
        assert record["video"]["name"] == name
        standard = stim.read_video_behavior_sdt(video, name[-2:])
        assert record["render"]["n_views"] == standard["render"]["n_views"]      # the same answers
        assert record["video"]["stimulus_id"] == standard["video"]["stimulus_id"]


@pytest.mark.cluster
def test_real_confidence_values_of_clip_1(stim):
    fw = stim.read_video_behavior_sdt_confidence(1, "fw")
    rv = stim.read_video_behavior_sdt_confidence(1, "rv")
    assert (fw["source"]["dprime_conf"], fw["source"]["c_conf"]) == (1.6343, -0.2698)
    assert fw["source"]["at_ceiling"] is False
    assert (fw["render"]["n_views"], fw["render"]["evidence"]) == (18, -1.0870)
    assert (rv["render"]["n_views"], rv["render"]["evidence"]) == (17, 0.5473)


@pytest.mark.cluster
def test_real_confidence_table(stim):
    """The table against the files of all videos, and against the standard annotation."""
    df = stim.read_behavior_sdt_confidence_table()
    assert CONFIDENCE_TABLE_COLUMNS <= set(df.columns)
    assert df.source_id.is_unique
    assert set(df.source_id) == {f"{video:04d}" for video in range(1, 2180)}
    assert df.at_ceiling.dtype == bool and df.at_ceiling.sum() == 237

    def sources(annotation, fields):
        paths = [stim.get_video_annotation_dir(v) / annotation / f"{annotation}.yaml" for v in df.source_id]
        return pd.DataFrame([_parse_source(path, fields) for path in paths], columns=fields)

    fields = tuple(sorted(CONFIDENCE_SOURCE))
    pd.testing.assert_frame_equal(df[list(fields)], sources("behavior_sdt_confidence", fields))
    standard = sources("behavior_sdt", ("dprime", "c", "n_views_fw", "n_views_bw"))
    assert df[["n_views_fw", "n_views_bw"]].equals(standard[["n_views_fw", "n_views_bw"]])
    assert df.dprime_conf.corr(standard.dprime) == pytest.approx(0.93, abs=0.005)
    assert df.c_conf.corr(standard.c) == pytest.approx(0.88, abs=0.005)

    row = stim.read_behavior_sdt_confidence_table(video=547).iloc[0]
    assert row.yaml_path == "0547_fw.mp4/behavior_sdt_confidence/behavior_sdt_confidence.yaml"
    assert (stim.video_annotation_dir / row.yaml_path).exists()
    assert row.stimulus_id_bw == stim.read_video_behavior_sdt_confidence(547, "rv")["video"]["stimulus_id"]


@pytest.mark.cluster
def test_real_confidence_meta(stim):
    meta = stim.read_behavior_sdt_confidence_meta()
    assert (CONFIDENCE_YAML_KEYS - {"video", "render", "source"}) | {"table"} <= set(meta)
    assert meta["annotation_type"] == "behavior_sdt_confidence"
    clip = stim.read_video_behavior_sdt_confidence(1)
    for block in ("measure", "conventions", "corpus_context"):
        assert meta[block] == clip[block]


# ---------------------------------------------------------------------------
# motion-energy: HDF5-first, .npy fallback, per-video summary
# ---------------------------------------------------------------------------


@pytest.mark.cluster
def test_motion_energy_features_prefers_h5(stim):
    """If the .h5 exists, it's used and we get exactly its /motion_energy."""
    h5_path = stim._motion_energy_h5_path(1, "fw", 16)
    if not h5_path.exists():
        pytest.skip(f"HDF5 not yet on disk for this video: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        expected = f["motion_energy"][...]
    feats = stim.read_motion_energy_features(1, direction="fw", highest_freq=16)
    assert feats.shape == expected.shape
    assert feats.dtype == expected.dtype
    np.testing.assert_array_equal(feats, expected)
    # And channel-axis matches the filter-bank advert.
    info = stim.read_moten_filter_info(16)
    assert feats.shape[1] == info["meta"]["n_filters"]


@pytest.mark.cluster
def test_motion_energy_features_falls_back_to_npy(stim):
    """When only the legacy .npy exists, we read it and warn loudly."""
    h5_path = stim._motion_energy_h5_path(1, "fw", 32)
    npy_path = stim._motion_energy_npy_path(1, "fw", 32)
    if h5_path.exists() or not npy_path.exists():
        pytest.skip("32-Hz conversion state has moved on; this test is "
                    "specific to the .h5-missing / .npy-present window.")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        feats = stim.read_motion_energy_features(1, direction="fw", highest_freq=32)
    assert feats.ndim == 2 and feats.shape[1] > 0
    assert any(
        issubclass(w.category, DeprecationWarning) and "legacy .npy" in str(w.message)
        for w in caught
    ), "expected a DeprecationWarning naming the legacy .npy fallback"


@pytest.mark.cluster
def test_motion_energy_features_missing_raises(stim):
    """Neither the HDF5 nor the legacy NPY → DataNotFoundError naming both."""
    with pytest.raises(DataNotFoundError) as ei:
        stim.read_motion_energy_features(99999, direction="fw", highest_freq=16)
    msg = str(ei.value)
    assert "99999" in msg
    assert ".h5" in msg and ".npy" in msg


@pytest.mark.cluster
def test_motion_energy_summary_shape_when_present(stim):
    """If /motion_energy_summary is written, it's (n_filters,) and matches the
    temporal mean of /motion_energy (Nishimoto / Gallant-lab pooling)."""
    h5_path = stim._motion_energy_h5_path(1, "fw", 16)
    if not h5_path.exists():
        pytest.skip("HDF5 not yet on disk for this video")
    with h5py.File(h5_path, "r") as f:
        if "motion_energy_summary" not in f:
            pytest.skip(
                "/motion_energy_summary not yet written — HDF5 conversion is "
                "in progress; the reader is exercised by the missing-dataset "
                "test below."
            )
        per_frame = f["motion_energy"][...]
    summary = stim.read_motion_energy_summary(1, direction="fw", highest_freq=16)
    info = stim.read_moten_filter_info(16)
    assert summary.shape == (info["meta"]["n_filters"],)
    # The summary IS the temporal mean of the per-frame array.
    np.testing.assert_allclose(summary, per_frame.mean(axis=0), atol=1e-5)


@pytest.mark.cluster
def test_motion_energy_summary_raises_when_dataset_missing(stim):
    """During the conversion window, the summary read raises DataNotFoundError
    that names the missing dataset, not just a generic missing file."""
    h5_path = stim._motion_energy_h5_path(1, "fw", 16)
    if not h5_path.exists():
        pytest.skip("HDF5 not yet on disk for this video")
    with h5py.File(h5_path, "r") as f:
        if "motion_energy_summary" in f:
            pytest.skip("summary dataset is already written for this video")
    with pytest.raises(DataNotFoundError) as ei:
        stim.read_motion_energy_summary(1, direction="fw", highest_freq=16)
    assert "motion_energy_summary" in str(ei.value)


@pytest.mark.cluster
def test_motion_energy_summary_missing_file_raises(stim):
    """When the HDF5 file itself is absent (e.g. 32 Hz mid-conversion or a
    bogus video id), the summary reader raises pointing at the missing file."""
    with pytest.raises(DataNotFoundError) as ei:
        stim.read_motion_energy_summary(99999, direction="fw", highest_freq=16)
    assert "99999" in str(ei.value)
    assert ".h5" in str(ei.value)


def test_motion_energy_path_helpers_pure_unit():
    """Path-building is pure: no cluster needed."""
    stim = StimuliInfoAccess()
    h5p = stim._motion_energy_h5_path(7, "rv", 32)
    npyp = stim._motion_energy_npy_path(7, "rv", 32)
    assert h5p.name == "0007_rv.h5"
    assert npyp.name == "0007_rv.npy"
    # The source bank is being renamed 32hz/16hz -> source_32hz/source_16hz;
    # the path helper resolves through the bank registry, so accept either name
    # while the rollout is in progress.
    assert h5p.parent.name in {"source_32hz", "32hz"}
    assert npyp.parent.name in {"source_32hz", "32hz"}
    assert h5p.parent.parent.name == "motion_energy"

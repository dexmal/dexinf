import json
import hashlib
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from dexinf.artifacts import file_record, read_json, write_json
from dexinf.distill import opendm_data as raw
from dexinf.models import get_definition


@pytest.fixture
def assets(tmp_path, monkeypatch):
    source_path = tmp_path / "teacher"
    source_path.mkdir()
    for name in raw.PROCESSOR_FILES:
        (source_path / name).write_text("{}")
    source = SimpleNamespace(
        path=source_path,
        definition=get_definition("dm05-robotwin2"),
        identity={
            "model_sha256": "a" * 64,
            "files": {p.name: file_record(p) for p in source_path.iterdir()},
        },
    )
    upstream = tmp_path / "opendm"
    for name in raw.TRANSFORM_FILES:
        p = upstream / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# fixture transform source\n")
    monkeypatch.setattr(raw, "resolve_source", lambda value: upstream)
    monkeypatch.setattr(raw.OpenDMRawBatches, "_initialize_pipeline", lambda *args: None)
    root = tmp_path / "dataset"
    images = root / "video"
    images.mkdir(parents=True)
    for name in ("head.mp4", "left.mp4", "right.mp4"):
        (images / name).write_bytes(b"fixture raw video bytes")
    episode = root / "jsonl/task/demo_0.jsonl"
    episode.parent.mkdir(parents=True)
    frames = []
    for i in range(4):
        frames.append(
            {
                "state": [float(i)] * 14,
                "prompt": "move bottle",
                **{
                    f"images_{n}": {"type": "video", "url": name, "frame_idx": i}
                    for n, name in enumerate(("head.mp4", "left.mp4", "right.mp4"), 1)
                },
            }
        )
    episode.write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")
    write_json(root / "index_cache.json", {"data": {str(episode): len(frames)}})
    manifest = tmp_path / "raw.json"
    raw.create_raw_manifest(
        source, jsonl_dir=root, image_dir=images, out=manifest, batch_size=2, world_size=2
    )
    monkeypatch.setenv("WORLD_SIZE", "2")
    return source, root, manifest


def test_raw_manifest_records_explicit_padding_and_lazy_sample_identity(assets):
    source, _, path = assets
    dataset = raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))
    assert dataset.manifest["sample_count"] == 3
    assert dataset.manifest["batching"]["repeated_head_samples"] == 1
    assert dataset.manifest["batching"]["sample_exposures_per_epoch"] == 4
    assert len(dataset) == 2
    assert [item["frame"] for item in dataset.entries[0]["samples"]] == [0, 1]
    assert [item["frame"] for item in dataset.entries[1]["samples"]] == [2, 0]
    assert dataset.entries[1]["samples"][-1] == dataset.entries[0]["samples"][0]
    assert dataset.manifest["created_at_utc8"].endswith("+08:00")
    assert dataset.manifest["training_settings"] == "unknown"
    assert dataset.manifest["public_clean_randomized_full_dataset"] is False
    assert "episode_layout" not in dataset.manifest
    assert "settings" not in dataset.manifest and "task_settings" not in dataset.manifest
    assert "setting" not in dataset.manifest["episodes"][0]
    assert not list(path.parent.rglob("*.safetensors"))


def test_raw_manifest_rejects_changed_teacher_norm(assets):
    source, _, path = assets
    (source.path / "norm_stats.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="content mismatch"):
        raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))


def test_raw_manifest_rejects_changed_video_and_index_frames(assets):
    source, root, path = assets
    manifest = read_json(path)
    manifest["episodes"][0]["frames"] = 3
    manifest["episodes"][0]["samples"] = 2
    write_json(path, manifest)
    with pytest.raises(ValueError, match="frame identity"):
        raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))
    manifest["episodes"][0]["frames"] = 4
    manifest["episodes"][0]["samples"] = 3
    write_json(path, manifest)
    (root / "video/head.mp4").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="content mismatch"):
        raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))


def test_raw_batch_schedule_cannot_silently_drop_or_change_world_size(assets, monkeypatch):
    source, _, path = assets
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))


def test_preparation_rejects_stale_relative_index(assets, tmp_path):
    source, root, _ = assets
    write_json(root / "index_cache.json", {"data": {"./data/robotwin2/jsonl/task/demo_0.jsonl": 4}})
    with pytest.raises(ValueError, match="absolute"):
        raw.create_raw_manifest(
            source, jsonl_dir=root, image_dir=root / "video", out=tmp_path / "new.json"
        )


def test_raw_assets_are_rechecked_after_startup(assets):
    source, root, path = assets
    dataset = raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))
    (root / "jsonl/task/demo_0.jsonl").write_text("{}\n{}\n")
    with pytest.raises(ValueError, match="episode changed"):
        dataset.sample(dataset.entries[0]["samples"][0])


@pytest.mark.parametrize("sampling", [None, "frame-replacement"])
def test_real_raw_batch_and_tail_match_original_opendm_pipeline(tmp_path, monkeypatch, sampling):
    """Opt-in CPU integration: real video decode, tokenizer, norms and action tails."""
    names = (
        "DEXINF_TEST_RAW_OPENDM_SOURCE",
        "DEXINF_TEST_RAW_TEACHER",
        "DEXINF_TEST_RAW_EPISODE",
        "DEXINF_TEST_RAW_IMAGE_DIR",
    )
    if not all(os.environ.get(name) for name in names):
        pytest.skip("set DEXINF_TEST_RAW_* paths for real OpenDM CPU preprocessing parity")
    import torch

    upstream, teacher, episode, image_dir = (Path(os.environ[name]).resolve() for name in names)
    source = SimpleNamespace(
        path=teacher,
        definition=get_definition("dm05-robotwin2"),
        identity={
            "model_sha256": "a" * 64,
            "files": {name: file_record(teacher / name) for name in raw.PROCESSOR_FILES},
        },
    )
    data = tmp_path / "dataset"
    nested_relative = Path(*episode.parts[-4:])
    nested = raw._nested_episode(nested_relative.as_posix())
    relative = nested_relative if nested else Path("jsonl") / episode.parent.name / episode.name
    target = data / relative
    target.parent.mkdir(parents=True)
    shutil.copyfile(episode, target)
    frames = episode.read_bytes().splitlines()
    write_json(data / "index_cache.json", {"data": {str(target): len(frames)}})
    manifest = raw.create_raw_manifest(
        source,
        jsonl_dir=data,
        image_dir=image_dir,
        out=tmp_path / "raw.json",
        opendm_source=upstream,
        batch_size=2,
        world_size=1,
        sampling=sampling,
        sampling_seed=42 if sampling else None,
    )
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("DEXINF_OPENDM_SOURCE", str(upstream))
    dataset = raw.OpenDMRawBatches(manifest, source, SimpleNamespace(batch_size=2))
    if nested:
        assert dataset.manifest["episode_layout"] == raw.NESTED_EPISODE_LAYOUT
        assert dataset.manifest["tasks"] == {nested["task"]: 1}
        assert dataset.manifest["training_settings"] == [nested["setting"]]
    from playground.dm05_robotwin2 import DM05DataConfig

    config = DM05DataConfig(jsonl_dir=str(data), image_dir=str(image_dir))
    # Teacher norm is the only deliberate override to the training experiment.
    config.norm_stats_path = lambda horizon: teacher / "norm_stats.json"
    reference, collator = config.build_dataset(dataset.processor, action_horizon=50)
    expected = collator([reference[item["frame"]] for item in dataset.entries[0]["samples"]])
    actual = dataset.load(0, device="cpu", dtype=torch.float32)
    assert set(actual) == raw.TENSOR_NAMES
    for name in sorted(raw.TENSOR_NAMES):
        assert actual[name].dtype == expected[name].dtype, name
        assert torch.equal(actual[name], expected[name]), name
    mixed = dataset.load(0, device="cpu", dtype=torch.bfloat16, action_dtype=torch.float32)
    assert mixed["action"].dtype == torch.float32
    assert torch.equal(mixed["action"], expected["action"])
    assert mixed["pixel_values"].dtype == torch.bfloat16
    assert torch.equal(mixed["pixel_values"], expected["pixel_values"].to(torch.bfloat16))
    tail_index = len(frames) - 2
    tail = dataset.sample(dataset.frame_identity(tail_index))
    original_tail = reference[tail_index]
    for name in sorted(raw.TENSOR_NAMES):
        assert torch.equal(tail[name], original_tail[name]), name
    assert torch.equal(tail["action"][:, :1], tail["action"][:, -1:])
    assert tail["action_mask"][..., :14].all()
    assert not tail["action_mask"][..., 14:].any()
    if os.environ.get("DEXINF_TEST_RAW_REPORT"):

        def tensor_record(tensor):
            raw_bytes = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            return {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }

        report_path = Path(os.environ["DEXINF_TEST_RAW_REPORT"])
        if sampling:
            report_path = report_path.with_name(report_path.stem + "-v2" + report_path.suffix)
        write_json(
            report_path,
            {
                "schema_version": 1,
                "kind": "opendm_raw_pipeline_parity",
                "status": "passed",
                "created_at_utc8": raw.utc8_now(),
                "opendm_revision": raw.OPENDM_REVISION,
                "teacher_processor_source_files": source.identity["files"],
                "teacher_path": str(teacher),
                "teacher_model_weights_loaded": False,
                "transform_files": dataset.manifest["transform_files"],
                "data_manifest_digest": dataset.digest,
                "data_schema_version": dataset.manifest["schema_version"],
                "batching": dataset.manifest["batching"],
                "epoch_record": getattr(dataset, "epoch_record", None),
                "batch_samples": dataset.entries[0]["samples"],
                "batch_tensors": {
                    name: tensor_record(actual[name]) for name in sorted(raw.TENSOR_NAMES)
                },
                "tail_sample": dataset.frame_identity(tail_index),
                "tail_tensors": {
                    name: tensor_record(tail[name]) for name in sorted(raw.TENSOR_NAMES)
                },
                "all_six_tensors_bitwise_equal": True,
                "tail_policy_equal": True,
                "scope": "real CPU preprocessing only; selected batch and final valid observation; no model inference or closed-loop quality",
            },
        )


def test_raw_v2_frame_draws_use_original_identity_and_new_digest(assets, tmp_path):
    from dexinf.distill.data import epoch_batch_indices

    source, root, old_path = assets
    path = raw.create_raw_manifest(
        source,
        jsonl_dir=root,
        image_dir=root / "video",
        out=tmp_path / "replacement.json",
        batch_size=2,
        world_size=2,
        sampling="frame-replacement",
        sampling_seed=42,
    )
    old = raw.OpenDMRawBatches(old_path, source, SimpleNamespace(batch_size=2))
    data = raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))
    assert data.manifest["schema_version"] == 2 and data.digest != old.digest
    assert data.manifest["dataset_revision"] == old.manifest["dataset_revision"]
    assert data.manifest["episode_tail_policy"] == old.manifest["episode_tail_policy"]
    assert [data.sample_identity(i)["frame"] for i in range(4)] == [0, 2, 1, 1]
    assert data.sample_identity(2) == data.sample_identity(3)
    assert data.entries[0]["draw_indices"] == [0, 1]
    assert data.entries[1]["draw_indices"] == [2, 3]
    assert epoch_batch_indices(data, seed=999, epoch=1, rank=1, world_size=2) == [1]
    assert data.epoch_record["epoch_seed"] == 43
    with pytest.raises(IndexError):
        data.sample_identity(4)
    with pytest.raises(IndexError):
        data.frame_identity(3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sampling_seed": 42},
        {"sampling": "frame-replacement"},
        {"sampling": "A"},
        {"sampling": "frame-replacement", "sampling_seed": -1},
        {"sampling": "task-setting-episode-replacement", "sampling_seed": -1},
    ],
)
def test_invalid_raw_sampling_options_rejected_before_inventory(assets, tmp_path, kwargs):
    source, root, _ = assets
    with pytest.raises(ValueError):
        raw.create_raw_manifest(
            source, jsonl_dir=root, image_dir=root / "video", out=tmp_path / "bad.json", **kwargs
        )
    assert not (tmp_path / "bad.json").exists()


def _nested_fixture(source, root, output, *, sampling=None):
    original = root / "jsonl/task/demo_0.jsonl"
    # Deliberately use non-sorted index insertion order, plus the same episode
    # number in both settings. Preparation must preserve both identities/order.
    paths = (
        "jsonl/task_b/randomized/episode0.jsonl",
        "jsonl/task_a/clean/episode0.jsonl",
        "jsonl/task_b/clean/episode0.jsonl",
    )
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, path)
    (root / "index_cache.json").write_text(json.dumps({"data": {str(root / p): 4 for p in paths}}))
    return raw.create_raw_manifest(
        source,
        jsonl_dir=root,
        image_dir=root / "video",
        out=output,
        batch_size=2,
        world_size=2,
        sampling=sampling,
        sampling_seed=42 if sampling else None,
    )


@pytest.mark.parametrize("sampling", [None, "frame-replacement"])
def test_nested_task_setting_identity_preserves_index_and_does_not_certify_full(
    assets, tmp_path, sampling
):
    source, root, _ = assets
    path = _nested_fixture(source, root, tmp_path / "nested.json", sampling=sampling)
    data = raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))
    m = data.manifest
    assert m["schema_version"] == (2 if sampling else 1)
    assert m["tasks"] == {"task_a": 1, "task_b": 2}
    assert m["training_settings"] == ["clean", "randomized"]
    assert m["settings"] == {"clean": 2, "randomized": 1}
    assert m["task_settings"] == {"task_a": {"clean": 1}, "task_b": {"clean": 1, "randomized": 1}}
    assert m["public_clean_randomized_full_dataset"] is False
    assert [e["path"] for e in m["episodes"]] == [
        "jsonl/task_b/randomized/episode0.jsonl",
        "jsonl/task_a/clean/episode0.jsonl",
        "jsonl/task_b/clean/episode0.jsonl",
    ]
    assert [data.frame_identity(i)["episode"] for i in (0, 3, 6)] == [
        e["path"] for e in m["episodes"]
    ]
    assert m["sample_count"] == 9
    assert [data.frame_identity(i)["frame"] for i in range(3)] == [0, 1, 2]


def test_nested_balanced_sampling_manifest_and_draws(assets, tmp_path):
    source, root, _ = assets
    original = root / "jsonl/task/demo_0.jsonl"
    paths = [
        f"jsonl/{task}/{setting}/episode0.jsonl"
        for task in ("task_a", "task_b")
        for setting in ("clean", "randomized")
    ]
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, path)
    write_json(root / "index_cache.json", {"data": {str(root / p): 4 for p in paths}})
    path = raw.create_raw_manifest(
        source,
        jsonl_dir=root,
        image_dir=root / "video",
        out=tmp_path / "balanced.json",
        batch_size=2,
        world_size=2,
        sampling="task-setting-episode-replacement",
        sampling_seed=42,
    )
    data = raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))
    assert data.manifest["batching"]["sampling"]["mode"] == "task-setting-episode-replacement"
    assert data.manifest["batching"]["sampling"]["stratum_count"] == 4
    assert data.epoch_record["algorithm"] == "numpy_pcg64_task_setting_episode_frame_v1"
    assert len(data._draws) == 12
    assert all(0 <= int(index) < 12 for index in data._draws)


@pytest.mark.parametrize(
    "mutation",
    [
        "task",
        "setting",
        "settings",
        "task_settings",
        "training_settings",
        "certification",
        "layout",
        "missing_layout",
    ],
)
def test_nested_metadata_tampering_is_rejected(assets, tmp_path, mutation):
    source, root, _ = assets
    path = _nested_fixture(source, root, tmp_path / "nested.json")
    m = read_json(path)
    if mutation in ("task", "setting"):
        m["episodes"][0][mutation] = "wrong"
    elif mutation in ("settings", "task_settings"):
        m[mutation] = {}
    elif mutation == "training_settings":
        m[mutation] = "unknown"
    elif mutation == "certification":
        m["public_clean_randomized_full_dataset"] = True
    elif mutation == "layout":
        m["episode_layout"] = "unknown"
    else:
        del m["episode_layout"]
    write_json(path, m)
    with pytest.raises(ValueError, match="identity|coverage|layout|provenance"):
        raw.OpenDMRawBatches(path, source, SimpleNamespace(batch_size=2))


@pytest.mark.parametrize(
    "relative",
    [
        "jsonl/task/clean/demo_0.jsonl",
        "jsonl/task/unknown/episode0.jsonl",
        "jsonl/task/clean/extra/episode0.jsonl",
    ],
)
def test_ambiguous_nested_layout_is_not_guessed(assets, tmp_path, relative):
    source, root, _ = assets
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "jsonl/task/demo_0.jsonl", path)
    write_json(root / "index_cache.json", {"data": {str(path): 4}})
    with pytest.raises(ValueError, match="Unsupported nested"):
        raw.create_raw_manifest(
            source, jsonl_dir=root, image_dir=root / "video", out=tmp_path / "bad.json"
        )


def test_mixed_flat_nested_index_is_rejected(assets, tmp_path):
    source, root, _ = assets
    nested = root / "jsonl/task/clean/episode0.jsonl"
    nested.parent.mkdir(parents=True)
    flat = root / "jsonl/task/demo_0.jsonl"
    shutil.copyfile(flat, nested)
    write_json(root / "index_cache.json", {"data": {str(flat): 4, str(nested): 4}})
    with pytest.raises(ValueError, match="mix legacy"):
        raw.create_raw_manifest(
            source, jsonl_dir=root, image_dir=root / "video", out=tmp_path / "bad.json"
        )

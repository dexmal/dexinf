"""Lazy RoboTwin2 JSONL/video batches using the pinned OpenDM transforms."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from dexinf.artifacts import (
    contained_file,
    file_record,
    read_json,
    validate_files,
    write_json,
    utc8_now,
)
from dexinf.integrations.opendm.source import OPENDM_REVISION, resolve_source

from ._io import digest_json

TRANSFORM_FILES = (
    "opendm/data/dataset.py",
    "opendm/data/transforms.py",
    "opendm/data/augmentations.py",
    "opendm/data/collator.py",
    "opendm/data/normalize.py",
    "opendm/constants/robot.py",
    "opendm/dataset/robotwin2.py",
    "playground/dm05_robotwin2.py",
)
PROCESSOR_FILES = (
    "config.json",
    "norm_stats.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
)
TENSOR_NAMES = {
    "input_ids",
    "attention_mask",
    "token_type_ids",
    "pixel_values",
    "action",
    "action_mask",
}
EPISODE_TAIL_POLICY = (
    "exclude_final_observation;future_state_from_next_frame;repeat_last_state_to_horizon"
)
NESTED_EPISODE_LAYOUT = "jsonl_task_setting_episode_v1"


def _nested_episode(relative: str) -> dict | None:
    parts = Path(relative).parts
    if (
        len(parts) == 4
        and parts[0] == "jsonl"
        and parts[2] in ("clean", "randomized")
        and re.fullmatch(r"episode[0-9]+\.jsonl", parts[3])
    ):
        return {"task": parts[1], "setting": parts[2]}
    return None


def _settings_metadata(episodes: list[dict]) -> dict:
    settings = Counter(item["setting"] for item in episodes)
    tasks = {}
    for episode in episodes:
        tasks.setdefault(episode["task"], Counter())[episode["setting"]] += 1
    return {
        "training_settings": sorted(settings),
        "settings": dict(sorted(settings.items())),
        "task_settings": {
            task: dict(sorted(counts.items())) for task, counts in sorted(tasks.items())
        },
    }


def _definition(source) -> dict:
    d = source.definition
    expected = {
        "model_id": "dm05-robotwin2",
        "family": "dm05",
        "state_dim": 14,
        "action_dim": 14,
        "chunk_size": 50,
        "add_state": True,
    }
    if any(d.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "Raw OpenDM data currently requires the registered RoboTwin2 base contract"
        )
    if d.get("sampling") != {"method": "legacy_euler", "steps": 10}:
        raise ValueError("Raw training data must bind the original 10-NFE teacher")
    return d


def _preprocessing(source) -> dict:
    d = _definition(source)
    return {
        **{
            key: d[key] for key in ("cameras", "state_dim", "action_dim", "chunk_size", "add_state")
        },
        "internal_action_dim": 32,
        "normalization": "q01_q99",
        "state_clip": True,
        "history": False,
        "action_mode": "absolute",
        "n_bins": 256,
        "max_length": 1024,
        "augmentation": "NoAugmentationPipeline",
        "source_files": {
            name: source.identity["files"][name]["sha256"] for name in PROCESSOR_FILES
        },
    }


def _lines(path: Path) -> tuple[bytes, list[bytes]]:
    raw = path.read_bytes()
    lines = raw.splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"Episode must contain nonempty JSONL lines: {path}")
    return raw, lines


def _video_path(image_dir: Path, entry: dict, cache=None) -> Path:
    if not isinstance(entry, dict) or entry.get("type") != "video":
        raise ValueError("RoboTwin2 raw inputs require video entries")
    if not isinstance(entry.get("url"), str) or not entry["url"]:
        raise ValueError("Video entry must have a nonempty URL")
    if type(entry.get("frame_idx")) is not int or entry["frame_idx"] < 0:
        raise ValueError("Video frame_idx must be a nonnegative integer")
    if cache is not None and entry["url"] in cache:
        return cache[entry["url"]]
    # Resolve exactly as upstream LoadImages, then apply the manifest containment rule.
    candidate = Path(os.path.join(str(image_dir), entry["url"].lstrip("./")))
    try:
        relative = candidate.relative_to(image_dir).as_posix()
    except ValueError as error:
        raise ValueError("Video URL escapes the configured image directory") from error
    result = contained_file(image_dir, relative)
    if cache is not None:
        cache[entry["url"]] = result
    return result


def create_raw_manifest(
    source,
    *,
    jsonl_dir,
    image_dir,
    out,
    opendm_source=None,
    batch_size=8,
    world_size=1,
    sampling=None,
    sampling_seed=None,
) -> Path:
    """Hash raw assets once; no image tensor is materialized or training launched."""
    _definition(source)
    for name, value in (("batch_size", batch_size), ("world_size", world_size)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if sampling not in (None, "frame-replacement", "task-setting-episode-replacement"):
        raise ValueError("Unknown explicit replacement sampling mode")
    if (sampling is None) != (sampling_seed is None):
        raise ValueError("sampling and sampling_seed must be specified together")
    if sampling == "frame-replacement":
        from .sampler import replacement_plan

        replacement_plan(1, batch_size, world_size, sampling_seed)
    elif sampling is not None:
        from .sampler import validate_sampling_seed

        validate_sampling_seed(sampling_seed)
    output = Path(out).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Refusing to overwrite raw data manifest: {output}")
    upstream = resolve_source(opendm_source)
    if upstream is None:
        raise ValueError("Raw data preparation requires the pinned OpenDM checkout")
    root, images = Path(jsonl_dir).resolve(strict=True), Path(image_dir).resolve(strict=True)
    index_path = contained_file(root, "index_cache.json")
    index_record = file_record(index_path)
    index = read_json(index_path).get("data")
    if not isinstance(index, dict) or not index:
        raise ValueError(
            "index_cache.json must contain the upstream file-to-frame-count data mapping"
        )
    files, episodes, videos, tasks = {}, [], set(), Counter()
    layouts = set()
    video_paths = {}
    # Preserve the upstream population order in both manifest versions.
    for name, expected_frames in index.items():
        path = Path(name)
        if not path.is_absolute():
            raise ValueError(
                "Raw index entries must be absolute; do not use a stale relative-path index"
            )
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError(f"Indexed episode escapes jsonl_dir: {name}") from error
        path = contained_file(root, relative)
        if path.suffix != ".jsonl" or relative in files:
            raise ValueError("Index must contain unique JSONL episodes")
        raw, lines = _lines(path)
        if type(expected_frames) is not int or expected_frames != len(lines) or expected_frames < 2:
            raise ValueError(f"Index frame count differs from actual usable episode: {relative}")
        for line in lines:
            sample = json.loads(line)
            state = sample.get("state")
            if (
                not isinstance(state, list)
                or len(state) != 14
                or any(
                    isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                    for x in state
                )
            ):
                raise ValueError(f"Expected 14 finite state values in {relative}")
            if (
                "action" in sample
                or not isinstance(sample.get("prompt"), str)
                or not sample["prompt"].strip()
            ):
                raise ValueError(
                    "This raw dataset contract uses future states as actions and a real prompt"
                )
            for key in ("images_1", "images_2", "images_3"):
                videos.add(_video_path(images, sample.get(key), video_paths))
        record = {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
        files[relative] = record
        nested = _nested_episode(relative)
        # New manifests recognize only the explicit public nested layout. Do not
        # guess a task from a setting directory or accept a mixed population.
        if nested is None and "jsonl" == Path(relative).parts[0] and len(Path(relative).parts) > 3:
            raise ValueError(
                "Unsupported nested episode layout; expected jsonl/<task>/{clean,randomized}/episodeN.jsonl"
            )
        layouts.add("nested" if nested else "legacy")
        if len(layouts) != 1:
            raise ValueError("Raw index must not mix legacy flat and task/setting episode layouts")
        task = nested["task"] if nested else path.parent.name
        tasks[task] += 1
        episodes.append(
            {
                "path": relative,
                "task": task,
                "frames": len(lines),
                "samples": len(lines) - 1,
                **({"setting": nested["setting"]} if nested else {}),
            }
        )
    video_records = {
        path.relative_to(images).as_posix(): file_record(path) for path in sorted(videos)
    }
    samples = sum(e["samples"] for e in episodes)
    multiple = batch_size * world_size
    padded = (-samples) % multiple
    source_files = {name: source.identity["files"][name] for name in PROCESSOR_FILES}
    validate_files(source.path, source_files)
    manifest = {
        "schema_version": 1,
        "kind": "snapflow_opendm_raw",
        "created_at_utc8": utc8_now(),
        "model_id": source.definition["model_id"],
        "source_model_sha256": source.identity["model_sha256"],
        "dataset_root": str(root),
        "image_dir": str(images),
        "index": {"path": "index_cache.json", **index_record},
        "files": files,
        "videos": video_records,
        "episodes": episodes,
        "sample_count": samples,
        "tasks": dict(sorted(tasks.items())),
        "training_settings": "unknown",
        "public_clean_randomized_full_dataset": False,
        "dataset_revision": digest_json(
            {"index": index_record, "files": files, "videos": video_records}
        ),
        "transform_revision": OPENDM_REVISION,
        "opendm_source": str(upstream),
        "transform_files": {name: file_record(upstream / name) for name in TRANSFORM_FILES},
        "preprocessing": _preprocessing(source),
        "episode_tail_policy": EPISODE_TAIL_POLICY,
        "batching": {
            "batch_size": batch_size,
            "world_size": world_size,
            "tail_policy": "repeat_head",
            "sample_order": "index_insertion_order_then_frame_ascending",
            "shuffle": "runner_epoch_shuffle_of_batches_only",
            "repeated_head_samples": padded,
            "sample_exposures_per_epoch": samples + padded,
        },
    }
    if sampling is not None:
        manifest["schema_version"] = 2
        if sampling == "frame-replacement":
            manifest["batching"] = replacement_plan(samples, batch_size, world_size, sampling_seed)
        else:
            from .sampler import balanced_replacement_plan

            manifest["batching"] = balanced_replacement_plan(
                episodes, batch_size, world_size, sampling_seed
            )
    if layouts == {"nested"}:
        manifest["episode_layout"] = NESTED_EPISODE_LAYOUT
        manifest.update(_settings_metadata(episodes))
    write_json(output, manifest)
    return output


class _Entries(Sequence):
    """Compute sample identities on demand instead of storing 558k dictionaries."""

    def __init__(self, owner):
        self.owner = owner

    def __len__(self):
        return self.owner.batch_count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        samples = [
            self.owner.sample_identity(index * self.owner.batch_size + i)
            for i in range(self.owner.batch_size)
        ]
        result = {"samples": samples}
        if self.owner.manifest["schema_version"] == 2:
            result["draw_indices"] = list(
                range(index * self.owner.batch_size, (index + 1) * self.owner.batch_size)
            )
        return result


class OpenDMRawBatches:
    """PreparedBatches-compatible lazy batches; preprocessing remains on CPU."""

    def __init__(self, data, source, recipe):
        self.path = Path(data).resolve()
        if self.path.is_dir():
            self.path /= "manifest.json"
        m = self.manifest = read_json(self.path)
        if (
            type(m.get("schema_version")) is not int
            or m["schema_version"] not in (1, 2)
            or m.get("kind") != "snapflow_opendm_raw"
        ):
            raise ValueError("Expected snapflow_opendm_raw schema version 1 or 2")
        self.definition = _definition(source)
        if (
            m.get("model_id") != self.definition["model_id"]
            or m.get("source_model_sha256") != source.identity["model_sha256"]
            or m.get("preprocessing") != _preprocessing(source)
        ):
            raise ValueError("Raw data manifest teacher/preprocessing identity mismatch")
        upstream = resolve_source(os.environ.get("DEXINF_OPENDM_SOURCE") or m.get("opendm_source"))
        if upstream is None or m.get("transform_revision") != OPENDM_REVISION:
            raise ValueError("Raw data requires the pinned OpenDM transforms")
        if set(m.get("transform_files", {})) != set(TRANSFORM_FILES):
            raise ValueError("Raw transform source inventory is incomplete")
        validate_files(upstream, m["transform_files"])
        validate_files(
            source.path, {name: source.identity["files"][name] for name in PROCESSOR_FILES}
        )
        self.root, self.images = Path(m["dataset_root"]), Path(m["image_dir"])
        if file_record(contained_file(self.root, m["index"]["path"])) != {
            k: m["index"][k] for k in ("sha256", "size_bytes")
        }:
            raise ValueError("Raw data index changed")
        original_index = read_json(contained_file(self.root, m["index"]["path"])).get("data", {})
        expected_index = {
            Path(name).relative_to(self.root).as_posix(): frames
            for name, frames in original_index.items()
        }
        validate_files(self.root, m["files"])
        validate_files(self.images, m["videos"])
        if m.get("dataset_revision") != digest_json(
            {
                "index": {k: m["index"][k] for k in ("sha256", "size_bytes")},
                "files": m["files"],
                "videos": m["videos"],
            }
        ):
            raise ValueError("Raw dataset revision mismatch")
        self.episodes = m["episodes"]
        layout = m.get("episode_layout")
        if layout not in (None, NESTED_EPISODE_LAYOUT):
            raise ValueError("Unsupported raw episode layout")
        self.ends, total = [], 0
        paths = set()
        for episode in self.episodes:
            path = episode["path"]
            if (
                path in paths
                or path not in m["files"]
                or type(episode.get("frames")) is not int
                or episode["frames"] < 2
                or episode.get("samples") != episode["frames"] - 1
            ):
                raise ValueError("Invalid raw episode/sample inventory")
            identity = _nested_episode(path) if layout else {"task": Path(path).parent.name}
            if (
                identity is None
                or expected_index.get(path) != episode["frames"]
                or any(episode.get(key) != value for key, value in identity.items())
            ):
                raise ValueError(
                    "Raw episode/frame identity disagrees with the hashed upstream index"
                )
            paths.add(path)
            total += episode["samples"]
            self.ends.append(total)
        if (
            paths != set(m["files"])
            or paths != set(expected_index)
            or total != m.get("sample_count")
            or total <= 0
        ):
            raise ValueError("Raw episode inventory does not cover the declared dataset")
        if (
            [(item["path"], item["frames"]) for item in self.episodes]
            != list(expected_index.items())
            or m.get("tasks") != dict(Counter(item["task"] for item in self.episodes))
            or m.get("episode_tail_policy") != EPISODE_TAIL_POLICY
            or m.get("public_clean_randomized_full_dataset") is not False
        ):
            raise ValueError("Raw sample order, task coverage or tail/settings provenance mismatch")
        settings = _settings_metadata(self.episodes) if layout else {"training_settings": "unknown"}
        if any(m.get(key) != value for key, value in settings.items()):
            raise ValueError("Raw setting coverage disagrees with the hashed episode paths")
        self.sample_count = total
        plan = m["batching"]
        self.batch_size = recipe.batch_size
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        repeats = (-total) % (self.batch_size * world_size)
        if m["schema_version"] == 2:
            from .sampler import validate_replacement_plan

            validate_replacement_plan(plan, total, self.batch_size, world_size, self.episodes)
        elif (
            plan.get("batch_size") != self.batch_size
            or plan.get("world_size") != world_size
            or plan.get("tail_policy") != "repeat_head"
            or plan.get("repeated_head_samples") != repeats
            or plan.get("sample_exposures_per_epoch") != total + repeats
            or plan.get("sample_order") != "index_insertion_order_then_frame_ascending"
            or plan.get("shuffle") != "runner_epoch_shuffle_of_batches_only"
        ):
            raise ValueError("Raw batch schedule differs from recipe/WORLD_SIZE")
        self.batch_count = plan["sample_exposures_per_epoch"] // self.batch_size
        self.entries = _Entries(self)
        self.digest = digest_json(m)
        if m["schema_version"] == 2:
            self.set_epoch(0)
        self._initialize_pipeline(upstream, source)

    def set_epoch(self, epoch):
        if self.manifest["schema_version"] != 2:
            raise ValueError("Only raw v2 has a frame sampling epoch")
        from .sampler import replacement_epoch

        self._draws, self.epoch_record = replacement_epoch(
            self.manifest["batching"], self.sample_count, epoch, self.episodes
        )

    def _initialize_pipeline(self, upstream, source):
        # Refuse a previously imported package from a different checkout.
        for name, module in tuple(sys.modules.items()):
            if name == "opendm" or name.startswith("opendm."):
                origin = getattr(module, "__file__", None)
                if origin and not Path(origin).resolve().is_relative_to(upstream):
                    raise ValueError(f"Already imported OpenDM comes from another checkout: {name}")
        sys.path.insert(0, str(upstream))
        from transformers import AutoProcessor
        from opendm.constants.robot import ActionMode, RobotType, ROBOT_STATE_DESCS
        from opendm.data.augmentations import NoAugmentationPipeline
        from opendm.data.collator import TrainingCollator
        from opendm.data.transforms import (
            BuildAction,
            LoadImages,
            PixelTransform,
            Normalize,
            ChatTokenization,
            PadAction,
            Pipeline,
        )

        self.processor = AutoProcessor.from_pretrained(
            str(source.path), trust_remote_code=True, local_files_only=True
        )
        self.pipeline = Pipeline(
            [
                BuildAction(50, ActionMode.ABSOLUTE),
                LoadImages(["images_1", "images_2", "images_3"], image_dir=str(self.images)),
                PixelTransform(NoAugmentationPipeline()),
                Normalize(
                    str(source.path / "norm_stats.json"),
                    ["state", "action"],
                    use_quantiles=True,
                    clip_to_bounds=True,
                ),
                ChatTokenization(
                    self.processor,
                    n_bins=256,
                    max_length=1024,
                    image_prompts=self.definition["image_prompts"],
                    add_state=True,
                    is_history=False,
                ),
                PadAction(32),
            ]
        )
        self.collator = TrainingCollator(self.processor.tokenizer.pad_token_id, max_length=1024)
        self.dataset_meta = {
            "robot_type": RobotType.ALOHA_ROBOTWIN2.value,
            "state_desc": ROBOT_STATE_DESCS[RobotType.ALOHA_ROBOTWIN2],
        }

    def __len__(self):
        return self.batch_count

    def sample_identity(self, exposure_index):
        if self.manifest["schema_version"] == 2:
            if type(exposure_index) is not int or not 0 <= exposure_index < len(self._draws):
                raise IndexError(exposure_index)
            index = int(self._draws[exposure_index])
        else:
            index = exposure_index % self.sample_count
        return self.frame_identity(index)

    def frame_identity(self, index):
        if type(index) is not int or not 0 <= index < self.sample_count:
            raise IndexError(index)
        episode_index = bisect.bisect_right(self.ends, index)
        start = self.ends[episode_index - 1] if episode_index else 0
        return {
            "dataset": self.manifest["dataset_revision"],
            "episode": self.episodes[episode_index]["path"],
            "frame": index - start,
        }

    def sample(self, identity):
        if identity.get("dataset") != self.manifest["dataset_revision"]:
            raise ValueError("Sample belongs to another raw dataset")
        path = contained_file(self.root, identity["episode"])
        raw, lines = _lines(path)
        expected = self.manifest["files"][identity["episode"]]
        if (
            len(raw) != expected["size_bytes"]
            or hashlib.sha256(raw).hexdigest() != expected["sha256"]
        ):
            raise ValueError("Raw episode changed during training")
        frame = identity["frame"]
        if type(frame) is not int or not 0 <= frame < len(lines) - 1:
            raise ValueError("Raw sample frame is outside the valid upstream range")
        sample = json.loads(lines[frame])
        for key in ("images_1", "images_2", "images_3"):
            video = _video_path(self.images, sample[key])
            relative = video.relative_to(self.images).as_posix()
            if file_record(video) != self.manifest["videos"].get(relative):
                raise ValueError("Raw video changed during training")
        sample["raw_lines"] = lines
        sample["meta_data"] = {**self.dataset_meta, "frame_index": frame}
        return self.pipeline(sample)

    def load(self, index, *, device, dtype, action_dtype=None):
        import torch
        from .method import action_mask_for

        batch = self.collator([self.sample(item) for item in self.entries[index]["samples"]])
        if set(batch) != TENSOR_NAMES or tuple(batch["action"].shape) != (self.batch_size, 50, 32):
            raise ValueError("OpenDM collator returned an unsupported training batch")
        mask = action_mask_for(batch["action"], batch["action_mask"])
        if mask[..., 14:].any() or torch.any(batch["action"][..., 14:] != 0):
            raise ValueError("Padded action dimensions must remain masked and zero")
        if tuple(batch["pixel_values"].shape) != (self.batch_size * 3, 3, 448, 448):
            raise ValueError("OpenDM pixel batch shape mismatch")
        for name in ("pixel_values", "action"):
            if not torch.isfinite(batch[name]).all():
                raise ValueError(f"Nonfinite raw training tensor: {name}")
        action_dtype = dtype if action_dtype is None else action_dtype
        return {
            name: value.to(
                device=device,
                dtype=(
                    action_dtype
                    if name == "action"
                    else dtype
                    if value.is_floating_point()
                    else value.dtype
                ),
            )
            for name, value in batch.items()
        }

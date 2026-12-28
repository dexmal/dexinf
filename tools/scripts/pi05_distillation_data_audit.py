#!/usr/bin/env python3
"""Fail-closed, bounded audit of the real PI0.5 LIBERO training input path.

The audit intentionally samples ten frames from one deterministic episode for
each task: the episode's first frame and its final nine frames.  It checks the
official LeRobot episode clamp independently of dexinf's transform wrapper,
then compares the wrapper with OpenPI's loader composition.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
import torch

from dexinf.distill.pi05_data import PI05LiberoDataset


REPOSITORY = "physical-intelligence/libero"
TOKENIZER_URI = "gs://big_vision/paligemma_tokenizer.model"
TASKS = 40
EPISODES = 1693
FRAMES = 273465
HORIZON = 10
ACTION_DIM = 32
LIBERO_ACTION_DIM = 7


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def flatten(tree, prefix="") -> dict[str, np.ndarray]:
    if isinstance(tree, dict):
        output = {}
        for key in sorted(tree):
            name = f"{prefix}/{key}" if prefix else str(key)
            output.update(flatten(tree[key], name))
        return output
    if isinstance(tree, (list, tuple)):
        output = {}
        for index, value in enumerate(tree):
            name = f"{prefix}/{index}" if prefix else str(index)
            output.update(flatten(value, name))
        return output
    return {prefix: np.ascontiguousarray(as_numpy(tree))}


def tree_hash(tree) -> str:
    digest = hashlib.sha256()
    for name, value in flatten(tree).items():
        header = json.dumps(
            {"name": name, "dtype": value.dtype.str, "shape": list(value.shape)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        payload = value.tobytes(order="C")
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def assert_tree_equal(actual, expected, *, label: str) -> dict:
    left = flatten(actual)
    right = flatten(expected)
    if left.keys() != right.keys():
        raise AssertionError(
            f"{label}: tree keys differ: actual={sorted(left)} expected={sorted(right)}"
        )
    maximum = 0.0
    for key in left:
        a, b = left[key], right[key]
        if a.dtype != b.dtype or a.shape != b.shape:
            raise AssertionError(
                f"{label}/{key}: dtype/shape differ: {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
            )
        if not np.array_equal(a, b, equal_nan=False):
            if np.issubdtype(a.dtype, np.number):
                delta = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                maximum = max(maximum, delta)
            raise AssertionError(f"{label}/{key}: values differ (max_abs={maximum})")
    return {"leaf_count": len(left), "combined_sha256": tree_hash(actual), "max_abs": maximum}


def episode_bounds(raw, episode: int) -> tuple[int, int]:
    bounds = raw.episode_data_index
    start = int(as_numpy(bounds["from"])[episode])
    end = int(as_numpy(bounds["to"])[episode])
    if not 0 <= start < end <= len(raw):
        raise AssertionError(f"Invalid bounds for episode {episode}: [{start},{end})")
    return start, end


def choose_episodes(dataset: PI05LiberoDataset) -> list[dict]:
    """Choose the lowest episode index for every task using metadata only."""
    task_to_index = dataset.metadata.task_to_task_index
    selected: dict[int, dict] = {}
    for episode, record in sorted(dataset.metadata.episodes.items(), key=lambda item: int(item[0])):
        episode = int(episode)
        prompts = record.get("tasks", [])
        if len(prompts) != 1 or prompts[0] not in task_to_index:
            raise AssertionError(f"Episode {episode} has an unknown/non-single task: {prompts}")
        task = int(task_to_index[prompts[0]])
        if task not in selected:
            start, end = episode_bounds(dataset.raw, episode)
            if end - start < HORIZON:
                raise AssertionError(f"Episode {episode} is shorter than {HORIZON} frames")
            indices = [start, *range(end - 9, end)]
            if len(set(indices)) != HORIZON:
                raise AssertionError(f"Episode {episode} did not yield ten distinct audit frames")
            selected[task] = {
                "task_index": task,
                "task": prompts[0],
                "episode_index": episode,
                "episode_start": start,
                "episode_end_exclusive": end,
                "episode_length": end - start,
                "indices": indices,
            }
    if set(selected) != set(range(TASKS)):
        raise AssertionError(f"Expected task indices 0..{TASKS - 1}, got {sorted(selected)}")
    return [selected[index] for index in range(TASKS)]


def raw_action(raw, index: int) -> np.ndarray:
    value = as_numpy(raw.hf_dataset[index]["actions"])
    if value.shape != (LIBERO_ACTION_DIM,) or not np.isfinite(value).all():
        raise AssertionError(f"Invalid raw action at dataset index {index}: {value.shape}")
    return value


def expected_action_sequence(raw, index: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    source_indices = np.asarray([min(index + step, end - 1) for step in range(HORIZON)])
    expected = np.stack([raw_action(raw, int(source)) for source in source_indices])
    padding = np.asarray([index + step >= end for step in range(HORIZON)], dtype=bool)
    return expected, padding


def quantile_then_pad(raw_actions: np.ndarray, stats) -> np.ndarray:
    q01 = np.asarray(stats.q01)[..., : raw_actions.shape[-1]]
    q99 = np.asarray(stats.q99)[..., : raw_actions.shape[-1]]
    normalized = (raw_actions - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
    return np.pad(normalized, ((0, 0), (0, ACTION_DIM - raw_actions.shape[-1]))).astype(
        np.float32, copy=False
    )


def official_dataset(dataset: PI05LiberoDataset):
    from openpi import transforms
    from openpi.training.data_loader import TransformedDataset, transform_dataset

    prompted = TransformedDataset(
        dataset.raw, [transforms.PromptFromLeRobotTask(dataset.metadata.tasks)]
    )
    return transform_dataset(prompted, dataset.data_config, skip_norm_stats=False)


def package_versions(names) -> dict:
    values = {}
    for name in names:
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = None
    return values


def verify_dataset_manifest(root: Path, manifest: dict) -> dict:
    """Rehash every staged object; semantic sampling alone is not provenance."""
    records = []
    seen = set()
    for item in manifest["files"]:
        relative = item.get("path")
        if not isinstance(relative, str) or relative in seen:
            raise ValueError(f"Invalid/duplicate dataset manifest path: {relative!r}")
        seen.add(relative)
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(f"Dataset path escapes root: {relative}") from error
        record = file_record(path)
        if record["size_bytes"] != item.get("size_bytes"):
            raise ValueError(f"Dataset object size mismatch: {relative}")
        if record["sha256"] != item.get("sha256"):
            raise ValueError(f"Dataset object hash mismatch: {relative}")
        records.append(
            {"path": relative, "size_bytes": record["size_bytes"], "sha256": record["sha256"]}
        )
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {
        "objects_verified": len(records),
        "bytes_verified": sum(row["size_bytes"] for row in records),
        "object_inventory_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def source_records(script: Path) -> dict:
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
    import openpi.models.model as openpi_model
    import openpi.models.tokenizer as openpi_tokenizer
    import openpi.training.data_loader as openpi_loader
    import openpi.transforms as openpi_transforms
    import dexinf.distill.pi05_data as pi05_data

    modules = {
        "audit_script": script,
        "dexinf_pi05_data": Path(inspect.getsourcefile(pi05_data)),
        "lerobot_dataset": Path(inspect.getsourcefile(lerobot_dataset)),
        "openpi_data_loader": Path(inspect.getsourcefile(openpi_loader)),
        "openpi_model": Path(inspect.getsourcefile(openpi_model)),
        "openpi_tokenizer": Path(inspect.getsourcefile(openpi_tokenizer)),
        "openpi_transforms": Path(inspect.getsourcefile(openpi_transforms)),
    }
    return {name: file_record(path) for name, path in modules.items()}


def audit(args) -> dict:
    source = Path(args.source).expanduser().resolve()
    data = Path(args.data).expanduser().resolve()
    manifest_path = Path(args.data_manifest).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1 or manifest.get("repository") != REPOSITORY:
        raise ValueError("Unexpected dataset manifest")
    if len(manifest.get("files", [])) != 1699:
        raise ValueError("The complete pinned dataset manifest must contain exactly 1699 files")
    dataset_integrity = verify_dataset_manifest(data, manifest)
    # PI05LiberoDataset checks every declared object before touching LeRobot.
    dataset = PI05LiberoDataset(data, source, manifest_path)
    if len(dataset) != FRAMES or dataset.metadata.total_episodes != EPISODES:
        raise AssertionError(
            f"Pinned LIBERO cardinality differs: frames={len(dataset)} "
            f"episodes={dataset.metadata.total_episodes}"
        )
    reference = official_dataset(dataset)
    episodes = choose_episodes(dataset)
    action_stats = dataset.data_config.norm_stats["actions"]

    sample_records = []
    contract_digest = hashlib.sha256()
    for episode in episodes:
        for position, index in enumerate(episode["indices"]):
            raw_item = dataset.raw[index]
            identity = {
                name: int(as_numpy(raw_item[name]))
                for name in ("index", "episode_index", "frame_index", "task_index")
            }
            if identity["index"] != index or identity["episode_index"] != episode["episode_index"]:
                raise AssertionError(f"Identity mismatch at {index}: {identity}")
            if identity["task_index"] != episode["task_index"]:
                raise AssertionError(f"Task mismatch at {index}: {identity}")
            if "actions_is_pad" not in raw_item:
                raise AssertionError(f"actions_is_pad missing at {index}")

            expected_raw, expected_pad = expected_action_sequence(
                dataset.raw, index, episode["episode_end_exclusive"]
            )
            future_source_indices = [
                min(index + step, episode["episode_end_exclusive"] - 1) for step in range(HORIZON)
            ]
            if any(
                source < episode["episode_start"] or source >= episode["episode_end_exclusive"]
                for source in future_source_indices
            ):
                raise AssertionError(f"Future action query crossed episode at {index}")
            actual_raw = as_numpy(raw_item["actions"])
            actual_pad = as_numpy(raw_item["actions_is_pad"]).astype(bool, copy=False)
            if not np.array_equal(actual_raw, expected_raw):
                raise AssertionError(f"Episode-clamped raw action mismatch at {index}")
            if not np.array_equal(actual_pad, expected_pad):
                raise AssertionError(
                    f"Padding mismatch at {index}: actual={actual_pad.tolist()} expected={expected_pad.tolist()}"
                )

            wrapped = dataset[index]
            official = reference[index]
            equality = assert_tree_equal(
                wrapped["model_input"], official, label=f"official-transform[{index}]"
            )
            expected_normalized = quantile_then_pad(expected_raw, action_stats)
            actual_normalized = np.asarray(wrapped["model_input"]["actions"], dtype=np.float32)
            if not np.array_equal(actual_normalized, expected_normalized):
                delta = float(np.max(np.abs(actual_normalized - expected_normalized)))
                raise AssertionError(f"q01/q99-then-pad mismatch at {index}: max_abs={delta}")
            if not np.array_equal(wrapped["tail_padding"], expected_pad):
                raise AssertionError(f"Wrapper lost actions_is_pad at {index}")

            model_input = wrapped["model_input"]
            contract = {
                "image": model_input["image"],
                "image_mask": model_input["image_mask"],
                "state": model_input["state"],
                "tokenized_prompt": model_input["tokenized_prompt"],
                "tokenized_prompt_mask": model_input["tokenized_prompt_mask"],
            }
            hashes = {
                "image_sha256": tree_hash(contract["image"]),
                "image_mask_sha256": tree_hash(contract["image_mask"]),
                "state_sha256": tree_hash(contract["state"]),
                "tokens_sha256": tree_hash(
                    {
                        "tokens": contract["tokenized_prompt"],
                        "mask": contract["tokenized_prompt_mask"],
                    }
                ),
                "contract_sha256": tree_hash(contract),
                "raw_actions_sha256": tree_hash(actual_raw),
                "normalized_actions_sha256": tree_hash(actual_normalized),
                "padding_sha256": tree_hash(actual_pad),
            }
            contract_digest.update(bytes.fromhex(hashes["contract_sha256"]))
            sample_records.append(
                {
                    "selection": "episode_first"
                    if position == 0
                    else f"episode_last_{10 - position}",
                    **identity,
                    "padding": actual_pad.tolist(),
                    "future_action_source_indices": future_source_indices,
                    "official_transform_exact": equality,
                    "normalization_max_abs": 0.0,
                    **hashes,
                }
            )

    from openpi.shared import download

    tokenizer = Path(download.maybe_download(TOKENIZER_URI, gs={"token": "anon"}))
    conversion = source / "dexinfer-pi05-conversion.json"
    provenance = {
        "dataset_manifest": file_record(manifest_path),
        "dataset_revision": manifest["revision"],
        "dataset_files": len(manifest["files"]),
        "dataset_bytes": sum(int(row["size_bytes"]) for row in manifest["files"]),
        "dataset_integrity": dataset_integrity,
        "teacher_weights": file_record(source / "model.safetensors"),
        "teacher_config": file_record(source / "config.json"),
        "teacher_conversion": file_record(conversion),
        "normalization": file_record(
            source / "assets" / "physical-intelligence" / "libero" / "norm_stats.json"
        ),
        "tokenizer": {"uri": TOKENIZER_URI, **file_record(tokenizer)},
        "source_code": source_records(Path(__file__).resolve()),
        "packages": package_versions(
            ["torch", "jax", "jaxlib", "lerobot", "openpi", "numpy", "sentencepiece"]
        ),
        "python": sys.version,
        "executable": sys.executable,
        "jax_platforms": os.environ.get("JAX_PLATFORMS"),
    }
    conversion_data = json.loads(conversion.read_text())
    expected_weight = conversion_data.get("converted_weight", {}).get("sha256")
    if expected_weight and provenance["teacher_weights"]["sha256"] != expected_weight:
        raise AssertionError("Teacher weight differs from its conversion receipt")

    return {
        "schema_version": 1,
        "status": "passed",
        "completed_at_utc8": now(),
        "scope": {
            "selection": "lowest episode index per task; first frame plus final nine frames",
            "tasks": TASKS,
            "episodes_sampled": TASKS,
            "dataset_episodes_total": EPISODES,
            "samples": len(sample_records),
            "dataset_frames_total": len(dataset),
            "claims_full_dataset_frame_coverage": False,
            "checks": [
                "explicit actions_is_pad",
                "independent raw future-action episode clamp and repeat-last",
                "independent q01/q99 normalization followed by zero-pad to 32",
                "exact OpenPI loader transform equality",
                "image/token/state contract hashes",
            ],
        },
        "provenance": provenance,
        "episodes": episodes,
        "sample_contract_chain_sha256": contract_digest.hexdigest(),
        "samples": sample_records,
    }


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    destination = Path(args.out).expanduser().resolve()
    try:
        result = audit(args)
    except Exception as error:
        write(
            destination,
            {
                "schema_version": 1,
                "status": "failed",
                "failed_at_utc8": now(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
    write(destination, result)


if __name__ == "__main__":
    main()

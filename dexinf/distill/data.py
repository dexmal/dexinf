"""Immutable, prepared training batches; raw dataset conversion is separate.

Input tensors are safetensors, never pickle. The manifest records the precise
teacher/preprocessing identity and every sample's dataset/episode/frame key.
"""

from pathlib import Path
import random

from ._io import digest_json, file_record, read_json, safe_file


def epoch_batch_indices(dataset, *, seed, epoch, rank, world_size):
    """Keep legacy batch shuffling; raw v2 already draws a global frame order."""
    if (
        dataset.manifest.get("kind") == "snapflow_opendm_raw"
        and dataset.manifest.get("schema_version") == 2
    ):
        dataset.set_epoch(epoch)
        return list(range(rank, len(dataset), world_size))
    order = list(range(len(dataset)))
    random.Random(seed + epoch).shuffle(order)
    return order[rank::world_size]


class PreparedBatches:
    def __init__(self, data, source, recipe):
        path = Path(data)
        self.path = path / "manifest.json" if path.is_dir() else path
        self.root = self.path.resolve().parent
        self.manifest = read_json(self.path)
        m = self.manifest
        if m.get("schema_version") != 1 or m.get("kind") != "snapflow_prepared_batches":
            raise ValueError(
                "Training requires snapflow_prepared_batches v1; raw dataset import is not implemented"
            )
        definition = source.definition
        if m.get("model_id") != definition["model_id"]:
            raise ValueError("Prepared data belongs to another model")
        if m.get("source_model_sha256") != source.identity["model_sha256"]:
            raise ValueError("Prepared data must bind the exact initial model")
        expected = {
            "cameras": definition["cameras"],
            "state_dim": definition["state_dim"],
            "action_dim": definition["action_dim"],
            "chunk_size": definition["chunk_size"],
            "add_state": definition["add_state"],
            "internal_action_dim": 32,
            "normalization": "q01_q99",
            "state_clip": True,
            "history": False,
        }
        contract = m.get("preprocessing", {})
        for name, value in expected.items():
            if contract.get(name) != value:
                raise ValueError(f"Prepared preprocessing mismatch: {name}")
        for name in (
            "norm_stats.json",
            "tokenizer.json",
            "processor_config.json",
            "chat_template.jinja",
        ):
            expected_hash = source.identity["files"][name]["sha256"]
            if contract.get("source_files", {}).get(name) != expected_hash:
                raise ValueError(f"Prepared preprocessing identity mismatch: {name}")
        for name in ("dataset_revision", "transform_revision", "episode_tail_policy"):
            if not isinstance(m.get(name), str) or not m[name]:
                raise ValueError(f"Prepared data must record {name}")
        self.entries = m.get("batches", [])
        if not self.entries:
            raise ValueError("Prepared dataset contains no batches")
        keys = set()
        paths = set()
        for entry in self.entries:
            path = safe_file(self.root, entry["path"])
            if path.suffix != ".safetensors" or str(path) in paths:
                raise ValueError("Each batch requires a unique safetensors file")
            paths.add(str(path))
            if file_record(path) != {
                "sha256": entry["sha256"],
                "size_bytes": entry["size_bytes"],
            }:
                raise ValueError(f"Prepared batch identity mismatch: {entry['path']}")
            samples = entry.get("samples", [])
            if not 0 < len(samples) <= recipe.batch_size:
                raise ValueError("Prepared batch size exceeds recipe.batch_size or is empty")
            for sample in samples:
                if set(sample) != {"dataset", "episode", "frame"}:
                    raise ValueError("Sample identity requires dataset, episode and frame")
                key = digest_json(sample)
                if key in keys:
                    raise ValueError("Prepared dataset repeats a sample key")
                keys.add(key)
        self.definition = definition
        self.digest = digest_json(m)

    def __len__(self):
        return len(self.entries)

    def load(self, index, *, device, dtype, action_dtype=None):
        import torch
        from safetensors.torch import load_file
        from .method import action_mask_for

        entry = self.entries[index]
        path = safe_file(self.root, entry["path"])
        # Catch a mutable shared dataset changed after startup validation.
        if file_record(path) != {
            "sha256": entry["sha256"],
            "size_bytes": entry["size_bytes"],
        }:
            raise ValueError("Prepared batch changed during training")
        batch = load_file(str(path), device="cpu")
        required = {
            "input_ids",
            "attention_mask",
            "token_type_ids",
            "pixel_values",
            "action",
            "action_mask",
        }
        if set(batch) != required:
            raise ValueError(f"Prepared tensor names must be exactly {sorted(required)}")
        b = len(entry["samples"])
        horizon = self.definition["chunk_size"]
        if tuple(batch["action"].shape) != (b, horizon, 32):
            raise ValueError("Prepared action shape differs from the effective model contract")
        mask = action_mask_for(batch["action"], batch["action_mask"])
        dim = self.definition["action_dim"]
        if mask[..., dim:].any() or torch.any(batch["action"][..., dim:] != 0):
            raise ValueError("Internal padded action dimensions must be masked and zero")
        if batch["input_ids"].ndim != 2 or batch["input_ids"].shape[0] != b:
            raise ValueError("input_ids must have shape [batch, prefix]")
        for name in ("input_ids", "attention_mask", "token_type_ids"):
            if batch[name].shape != batch["input_ids"].shape or batch[name].dtype not in (
                torch.int64,
                torch.int32,
                torch.bool,
            ):
                raise ValueError(f"Invalid prepared {name}")
        expected_pixels = (b * len(self.definition["cameras"]), 3, 448, 448)
        if tuple(batch["pixel_values"].shape) != expected_pixels:
            raise ValueError(f"pixel_values must have shape {expected_pixels}")
        if not torch.isfinite(batch["pixel_values"]).all():
            raise ValueError("pixel_values must be finite")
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

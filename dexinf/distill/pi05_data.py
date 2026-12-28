"""Pinned OpenPI/LeRobot LIBERO data with source sample identities retained."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

LIBERO_REPOSITORY = "physical-intelligence/libero"


class PI05LiberoDataset(torch.utils.data.Dataset):
    """Use the official transforms and episode-clamped future-action lookup.

    Dataset staging and object-hash verification happen before construction;
    ``manifest`` binds this reader to that exact downloaded revision. A partial
    data directory fails before LeRobot can download a different revision.
    """

    def __init__(self, root, checkpoint, manifest):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        from openpi.training.config import AssetsConfig, get_config
        from openpi import transforms

        self.root = Path(root).resolve()
        self.manifest = json.loads(Path(manifest).read_text())
        if self.manifest.get("repository") != LIBERO_REPOSITORY:
            raise ValueError("PI0.5 distillation requires the official LIBERO training dataset")
        revision = self.manifest.get("revision", "")
        if len(revision) != 40:
            raise ValueError("A pinned dataset commit is required")
        for item in self.manifest["files"]:
            path = self.root / item["path"]
            if (
                not path.is_relative_to(self.root)
                or not path.is_file()
                or path.stat().st_size != item["size_bytes"]
            ):
                raise ValueError(f"Incomplete staged LIBERO object: {item['path']}")
        self.config = get_config("pi05_libero")
        factory = dataclasses.replace(
            self.config.data,
            assets=AssetsConfig(
                assets_dir=str(Path(checkpoint) / "assets"), asset_id=LIBERO_REPOSITORY
            ),
        )
        self.data_config = factory.create(Path(checkpoint) / "assets", self.config.model)
        if self.data_config.norm_stats is None:
            raise ValueError("Teacher normalization assets are missing")
        self.metadata = LeRobotDatasetMetadata(LIBERO_REPOSITORY, root=self.root, revision=revision)
        self.raw = LeRobotDataset(
            LIBERO_REPOSITORY,
            root=self.root,
            revision=revision,
            delta_timestamps={
                key: [t / self.metadata.fps for t in range(10)]
                for key in self.data_config.action_sequence_keys
            },
            download_videos=False,
        )
        self.transform = transforms.compose(
            [
                transforms.PromptFromLeRobotTask(self.metadata.tasks),
                *self.data_config.repack_transforms.inputs,
                *self.data_config.data_transforms.inputs,
                transforms.Normalize(
                    self.data_config.norm_stats, use_quantiles=self.data_config.use_quantile_norm
                ),
                *self.data_config.model_transforms.inputs,
            ]
        )

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, index):
        raw = self.raw[index]
        identity = {
            key: int(raw[key].item())
            for key in ("index", "episode_index", "frame_index", "task_index")
        }
        # This diagnostic is NOT a dynamics/loss mask: official LeRobot repeats
        # the last action within an episode and OpenPI trains those targets too.
        if "actions_is_pad" not in raw:
            raise ValueError("Pinned LeRobot future-action padding evidence is missing")
        tail = np.asarray(raw["actions_is_pad"])
        sample = self.transform(raw)
        action = np.asarray(sample["actions"], dtype=np.float32)
        if action.shape != (10, 32) or not np.isfinite(action).all() or np.any(action[:, 7:] != 0):
            raise ValueError("Invalid normalized PI05 clean action target")
        return {"model_input": sample, "sample_id": identity, "tail_padding": tail}


def collate_pi05_numpy(items):
    """Stack in workers without creating Torch shared-memory tensors."""
    from openpi.training.data_loader import _collate_fn

    return {
        "model_input": _collate_fn([row["model_input"] for row in items]),
        "sample_id": [row["sample_id"] for row in items],
        "tail_padding": np.stack([row["tail_padding"] for row in items]),
    }


def finalize_pi05_batch(batch):
    """Convert a NumPy worker batch to the original parent-side Torch contract."""
    import jax
    from openpi.models.model import Observation

    values = jax.tree.map(torch.as_tensor, batch["model_input"])
    action = values["actions"].float()
    return {
        "observation": Observation.from_dict(values),
        "action": action,
        "action_mask": torch.ones_like(action, dtype=torch.bool),
        "sample_id": batch["sample_id"],
        "tail_padding": torch.as_tensor(batch["tail_padding"]),
    }


def collate_pi05(items):
    """Single-process compatibility path with the unchanged output contract."""
    return finalize_pi05_batch(collate_pi05_numpy(items))


def batch_to_device(batch, device):
    import jax

    return {
        **batch,
        "observation": jax.tree.map(lambda x: x.to(device), batch["observation"]),
        "action": batch["action"].to(device),
        "action_mask": batch["action_mask"].to(device),
    }

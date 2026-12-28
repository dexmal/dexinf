"""PI0.5 LIBERO inference transforms for the pinned 224×224 policy contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dexinf.models.pi05.tokenizer import Pi05Tokenizer


class Pi05LiberoTransforms:
    IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

    def __init__(self, norm_stats: Path, tokenizer: Pi05Tokenizer):
        stats = json.loads(norm_stats.read_text())["norm_stats"]
        self.state_q01 = np.asarray(stats["state"]["q01"])
        self.state_q99 = np.asarray(stats["state"]["q99"])
        self.action_q01 = np.asarray(stats["actions"]["q01"])
        self.action_q99 = np.asarray(stats["actions"]["q99"])
        if (
            self.state_q01.shape != (8,)
            or self.state_q99.shape != (8,)
            or self.action_q01.shape != (7,)
            or self.action_q99.shape != (7,)
            or not all(
                np.isfinite(x).all()
                for x in (self.state_q01, self.state_q99, self.action_q01, self.action_q99)
            )
        ):
            raise ValueError("PI0.5 LIBERO normalization geometry differs")
        self.tokenizer = tokenizer

    def input(self, observation: dict) -> dict:
        state = np.asarray(observation["observation/state"])
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("PI0.5 LIBERO requires eight finite state values")
        images = {}
        for source, target in (
            ("observation/image", "base_0_rgb"),
            ("observation/wrist_image", "left_wrist_0_rgb"),
        ):
            image = np.asarray(observation[source])
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError("PI0.5 LIBERO requires 224x224 RGB uint8 images")
            images[target] = image
        images["right_wrist_0_rgb"] = np.zeros_like(images["base_0_rgb"])
        tokens, token_mask = self.tokenizer.tokenize(observation["prompt"])
        normalized_state = (state - self.state_q01) / (
            self.state_q99 - self.state_q01 + 1e-6
        ) * 2.0 - 1.0
        return {
            "state": np.pad(normalized_state, (0, 24)),
            "image": images,
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
        }

    def output(self, normalized_actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(normalized_actions)
        if actions.shape != (10, 32) or not np.isfinite(actions).all():
            raise ValueError("PI0.5 LIBERO requires finite 10x32 normalized actions")
        return (actions[:, :7] + 1.0) / 2.0 * (
            self.action_q99 - self.action_q01 + 1e-6
        ) + self.action_q01

    def model_inputs(self, transformed: dict, *, device: str) -> tuple:
        """Build the pinned PI0.5 PyTorch inference tensors without OpenPI."""
        import torch

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("PI0.5 model inputs require a named CUDA device")
        if tuple(transformed["image"]) != self.IMAGE_KEYS:
            raise ValueError("PI0.5 image order differs")
        images = []
        image_masks = []
        for key in self.IMAGE_KEYS:
            image = np.asarray(transformed["image"][key])
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError(f"PI0.5 image geometry differs: {key}")
            # Match Observation.from_dict's CUDA uint8 conversion and arithmetic
            # order. In particular, this keeps the channels-last memory layout
            # required for bitwise SigLIP vision parity.
            image_gpu = torch.from_numpy(image.copy()).to(device)[None, ...]
            images.append(image_gpu.to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0)
            image_masks.append(
                torch.from_numpy(np.asarray(transformed["image_mask"][key]).copy()).to(device)[None]
            )
        tokens = torch.from_numpy(np.asarray(transformed["tokenized_prompt"]).copy()).to(
            device, dtype=torch.int64
        )[None, ...]
        token_masks = torch.from_numpy(np.asarray(transformed["tokenized_prompt_mask"]).copy()).to(
            device
        )[None, ...]
        state = torch.from_numpy(np.asarray(transformed["state"]).copy()).to(device)[None, ...]
        if (
            any(
                tuple(image.shape) != (1, 3, 224, 224) or image.dtype != torch.float32
                for image in images
            )
            or any(tuple(mask.shape) != (1,) or mask.dtype != torch.bool for mask in image_masks)
            or tuple(tokens.shape) != (1, 200)
            or tuple(token_masks.shape) != (1, 200)
            or tuple(state.shape) != (1, 32)
        ):
            raise ValueError("PI0.5 preprocessed model input geometry differs")
        return images, image_masks, tokens, token_masks, state

"""Run the verified native prefix needed for Thor activation calibration.

Calibration observes prefix MLP ranges before action sampling. This backend
uses the same frontend, vision/text embeddings, native profile and prefix
execution as the diagnostic policy, without loading its expert or HTTP server.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from dexinf.artifacts import hash_file
from dexinf.models.pi05.reference import upstream_observation
from dexinf.models.pi05.tokenizer import Pi05Tokenizer
from dexinf.models.pi05.transforms import Pi05LiberoTransforms
from dexinf.models.pi05.building.inference_weights import verify_candidate
from dexinf.models.pi05.building.native_geometry import prefix_tokens
from dexinf.models.pi05.building.native_prefix import NativePrefixStack
from dexinf.models.pi05.building.native_profile import (
    require_native_device,
    require_native_precision,
    thor_fp8_optimization_environment,
)
from dexinf.models.pi05.building.native_text import NativeTextEmbedding
from dexinf.models.pi05.building.native_stage import bits


class PrefixCalibration:
    def __init__(
        self,
        candidate: Path,
        vision_artifact: Path,
        vision_report: Path,
        native_dir: Path,
        *,
        device: str,
        prefix_execution: str = "device_kv",
        expert_execution: str = "full_graph",
        vision_engine: Path | None = None,
    ):
        import torch
        from dexinf.models.pi05.candidate_bundle import (
            _verify_native_build_manifest,
            thor_components,
        )
        from dexinf.models.pi05.vision_tensorrt import Pi05TensorRTVision
        from dexinf.models.pi05.vision_torchscript import Pi05TorchscriptVision

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("PI0.5 native candidate requires a named CUDA device")
        if prefix_execution != "device_kv" or expert_execution != "full_graph":
            raise ValueError("PI0.5 calibration requires the device_kv prefix profile")
        self.torch, self.device = torch, device
        self._closables = []
        native_build = _verify_native_build_manifest(native_dir)
        bundled = thor_components(
            vision_artifact.parent,
            native_dir,
            native_build=native_build,
            vision_engine=vision_engine,
            quantization=None,
        )
        vision_engine = bundled["vision_engine"]
        quantization = bundled["quantization"]
        require_native_device(torch, device, native_build)
        precision = require_native_precision(native_dir, native_build)
        self.prefix_tokens = prefix_tokens(native_dir)
        if self.prefix_tokens not in (968, 522):
            raise ValueError("PI0.5 calibration requires a 968- or 522-token native bucket")
        self.thor_optimized = native_build is not None and native_build["target"] == "sm_110"
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.manifest = verify_candidate(candidate)
        vision = json.loads(vision_report.read_text())
        if (
            vision.get("scope") != "pi05-torchscript-vision-export-fixed-input-diagnostic"
            or vision.get("source_model_sha256") != self.manifest["source_model_sha256"]
            or vision.get("vision_sha256") != hash_file(vision_artifact)
            or vision.get("bitwise_mismatches") != [0, 0, 0]
        ):
            raise ValueError("PI0.5 candidate vision identity differs")
        self.frontend = Pi05LiberoTransforms(
            candidate / "norm_stats.json", Pi05Tokenizer(candidate / "paligemma_tokenizer.model")
        )
        self._weight_view = tempfile.TemporaryDirectory(prefix="pi05-native-weights-")
        view = Path(self._weight_view.name)
        (view / "model.safetensors").symlink_to(
            (candidate / "weights.safetensors").resolve(strict=True)
        )
        try:
            self.vision = (
                Pi05TorchscriptVision(vision_artifact, device=device, graph=self.thor_optimized)
                if vision_engine is None
                else Pi05TensorRTVision(vision_engine, vision_artifact, device=device)
            )
            self.text = NativeTextEmbedding(
                view, native_dir / "libpi05-text-embedding.so", device=device
            )
            self._closables.append(self.text)
            with thor_fp8_optimization_environment(self.thor_optimized and precision == "thor_fp8"):
                self.prefix = NativePrefixStack(
                    view,
                    native_dir,
                    device=device,
                    mixed_weights=self.manifest.get("model_variant") == "snapflow1",
                    graph=self.thor_optimized,
                    generated_rope=True,
                )
            self._closables.append(self.prefix)
            if not self.prefix.has_device_path():
                raise ValueError("PI0.5 native bundle lacks full device prefix ABI")
            self.device_prefix_bridge = self.thor_optimized and hasattr(
                self.text.native, "pi05_text_embedding_run_device"
            )
            if quantization is not None:
                from dexinf.models.pi05.building.thor_calibrate import verify_calibration

                calibration = verify_calibration(
                    quantization,
                    self.manifest["effective_weight_sha256"],
                    hash_file(vision_engine if vision_engine is not None else vision_artifact),
                    prefix_tokens=self.prefix_tokens,
                    scale_source=self.prefix_tokens,
                )
                self.prefix.quantization_scales(
                    calibration["global_scales"][str(self.prefix_tokens)]
                )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for value in reversed(self._closables):
            value.close()
        self._closables.clear()
        if hasattr(self, "_weight_view"):
            self._weight_view.cleanup()

    def infer(self, request: dict) -> None:
        torch = self.torch
        transformed = self.frontend.input(upstream_observation(request))
        images, image_masks, tokens, token_masks, _ = self.frontend.model_inputs(
            transformed, device=self.device
        )
        prefix522 = self.prefix_tokens == 522
        if self.thor_optimized:
            masked_key = self.frontend.IMAGE_KEYS[2]
            if bool(transformed["image_mask"][masked_key]) or np.any(
                transformed["image"][masked_key]
            ):
                raise ValueError("PI0.5 third camera is not the constant masked image")
        with torch.inference_mode():
            embeddings = self.vision.encode_images(
                images[:2] if prefix522 else images, cache_masked=self.thor_optimized
            )
        camera_keys = self.frontend.IMAGE_KEYS[:2] if prefix522 else self.frontend.IMAGE_KEYS
        text_slots = 10 if prefix522 else 200
        valid_mask = np.concatenate(
            [
                *(np.full(256, transformed["image_mask"][key], np.uint8) for key in camera_keys),
                transformed["tokenized_prompt_mask"][:text_slots].astype(np.uint8),
            ]
        )
        if self.device_prefix_bridge:
            text = self.text.run_device(tokens.to(torch.int32).reshape(200))
            prefix_bits = torch.cat(
                [*embeddings, text.view(torch.bfloat16)[:, :text_slots]], dim=1
            ).view(torch.uint16)
        else:
            prefix_bits = np.ascontiguousarray(
                np.concatenate(
                    [
                        *(bits(embedding) for embedding in embeddings),
                        self.text.run(tokens.detach().cpu().numpy().reshape(200))[:, :text_slots],
                    ],
                    axis=1,
                )
            )
        self.prefix.run_device_kv(prefix_bits, valid_mask, None, None)

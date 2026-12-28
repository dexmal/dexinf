"""Strict converted-PyTorch PI0.5 control over the dexinf HTTP contract."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import threading
import time
from pathlib import Path

import numpy as np

from dexinf.artifacts import canonical_digest
from dexinf.models.pi05.reference import CAMERAS, serve, upstream_observation
from tools.scripts.pi05_diagnostic_trace import record_call, source_hashes
from dexinf.models.pi05.building.verify_conversion import verify_conversion


class ConvertedReference:
    def __init__(self, raw: Path, converted: Path, openpi: Path, noise_path: Path, *, device: str):
        import openpi as imported_openpi
        import torch
        from openpi.policies import policy_config
        from openpi.training import config as training_config

        if not device.startswith("cuda:") or not torch.cuda.is_available():
            raise ValueError("Converted PI0.5 reference requires CUDA")
        if Path(imported_openpi.__path__[0]).resolve(strict=True) != (
            openpi / "src/openpi"
        ).resolve(strict=True):
            raise ValueError("Converted PI0.5 OpenPI checkout differs")
        conversion = verify_conversion(raw, converted, openpi)
        self.noise = np.load(noise_path, allow_pickle=False)
        if (
            self.noise.shape != (10, 32)
            or self.noise.dtype != np.float32
            or not np.isfinite(self.noise).all()
        ):
            raise ValueError("Converted PI0.5 noise must be finite FP32 (10,32)")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        config = training_config.get_config("pi05_libero")
        config = dataclasses.replace(
            config, model=dataclasses.replace(config.model, pytorch_compile_mode=None)
        )
        self.policy = policy_config.create_trained_policy(
            config, converted, sample_kwargs={"num_steps": 10}, pytorch_device=device
        )
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if (
            torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
        ):
            raise ValueError("Converted PI0.5 precision changed")
        self.lock = threading.Lock()
        noise_sha = hashlib.sha256(self.noise.tobytes()).hexdigest()
        sources = source_hashes()
        self.identity = canonical_digest(
            {
                "runtime": "openpi-converted-pytorch-strict-reference",
                "source_model": conversion["source_model_sha256"],
                "effective_weights": conversion["inference_weight_identity"][
                    "effective_weight_sha256"
                ],
                "noise": noise_sha,
                "sources": sources,
            }
        )
        self.capabilities = {
            "schema_version": 1,
            "model_id": "pi05-libero",
            "family": "pi05",
            "variant": "converted-reference",
            "cameras": list(CAMERAS),
            "state_dim": 8,
            "action_dim": 7,
            "chunk_size": 10,
            "batch_size": 1,
            "bundle_sha256": self.identity,
            "runtime": "openpi-converted-pytorch-strict-reference",
            "candidate": False,
            "sampling_steps": 10,
            "noise_mode": "fixed",
            "fixed_noise_sha256": noise_sha,
            "source_model_sha256": conversion["source_model_sha256"],
            "effective_weight_sha256": conversion["inference_weight_identity"][
                "effective_weight_sha256"
            ],
            "source_sha256": sources,
            "torch_version": torch.__version__,
            "pytorch_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        }

    def infer(self, request: dict) -> dict:
        if request.get("expected_bundle_sha256") not in (None, self.identity):
            raise ValueError("Converted PI0.5 reference identity mismatch")
        observation = upstream_observation(request)
        start = time.perf_counter()
        with self.lock:
            output = self.policy.infer(observation, noise=self.noise)
            actions = np.asarray(output["actions"], dtype=np.float32)
            if actions.shape != (10, 7) or not np.isfinite(actions).all():
                raise ValueError("Converted PI0.5 action geometry differs")
            record_call(request, actions, self.noise, self.identity)
        return {
            "schema_version": 1,
            "model_id": "pi05-libero",
            "bundle_sha256": self.identity,
            "actions": actions.tolist(),
            "shape": [10, 7],
            "timings": {"policy_wall_ms": (time.perf_counter() - start) * 1000},
            "request_id": request.get("request_id"),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("raw", "converted", "openpi", "noise"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18036)
    args = parser.parse_args()
    backend = ConvertedReference(
        args.raw, args.converted, args.openpi, args.noise, device=args.device
    )
    serve(backend, args.host, args.port)


if __name__ == "__main__":
    main()

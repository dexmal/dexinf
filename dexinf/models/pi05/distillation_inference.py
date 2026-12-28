"""PyTorch PI0.5 distillation controls behind the existing HTTP contract."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
import re
import threading
import time

import numpy as np

from dexinf.artifacts import canonical_digest
from dexinf.models.pi05.reference import CAMERAS, upstream_observation


NOISE_PROTOCOL = "pi05-request-id-sha256-pcg64dxsm-f32-v1"
ARMS = {"original_t10": 10, "original_n1": 1, "snapflow_student": 1}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def paired_noise_key(request_id: str, seed: int) -> bytes:
    """Derive an arm-independent request-local key without consuming global RNG."""
    if not isinstance(request_id, str) or not request_id or len(request_id.encode()) > 4096:
        raise ValueError("Paired PI0.5 evaluation requires a nonempty bounded request_id")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("noise seed must be an unsigned 64-bit integer")
    return hashlib.sha256(
        NOISE_PROTOCOL.encode() + b"\0" + seed.to_bytes(8, "little") + b"\0" + request_id.encode()
    ).digest()


def paired_noise(request_id: str, seed: int) -> tuple[np.ndarray, str]:
    key = paired_noise_key(request_id, seed)
    entropy = np.frombuffer(key, dtype="<u8")
    generator = np.random.Generator(np.random.PCG64DXSM(entropy))
    noise = generator.standard_normal((10, 32), dtype=np.float32)
    if noise.shape != (10, 32) or noise.dtype != np.float32 or not np.isfinite(noise).all():
        raise RuntimeError("Request-local noise generation failed")
    return noise, hashlib.sha256(noise.tobytes()).hexdigest()


def validate_paired_noise_hash(actual: str | None, expected: str) -> str:
    """Fail closed when a request-local server omits or changes its noise evidence."""
    if not isinstance(actual, str) or not re.fullmatch(r"[0-9a-f]{64}", actual):
        raise ValueError("Request-local response lacks a valid noise_sha256")
    if actual != expected:
        raise ValueError("Request-local response used different paired noise")
    return actual


def checkpoint_contract(checkpoint: Path, arm: str) -> dict:
    checkpoint = Path(checkpoint).expanduser().resolve()
    if arm not in ARMS:
        raise ValueError(f"Unknown PI0.5 evaluation arm: {arm}")
    weights = checkpoint / "model.safetensors"
    config = checkpoint / "config.json"
    norm = checkpoint / "assets/physical-intelligence/libero/norm_stats.json"
    if not weights.is_file() or not config.is_file() or not norm.is_file():
        raise FileNotFoundError("PI0.5 evaluation checkpoint is incomplete")
    weights_sha = sha256(weights)
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if arm == "snapflow_student":
        if not isinstance(manifest, dict) or (
            manifest.get("schema_version") != 1
            or manifest.get("family") != "pi05"
            or manifest.get("kind") != "snapflow_student"
            or manifest.get("sampling") != "snapflow1"
        ):
            raise ValueError("SnapFlow evaluation requires a trained PI0.5 student manifest")
        if manifest.get("weights_sha256") != weights_sha:
            raise ValueError("Student weights differ from the trained export manifest")
    elif isinstance(manifest, dict) and manifest.get("kind") == "snapflow_student":
        raise ValueError("Original PI0.5 controls require the undistilled checkpoint")
    return {
        "checkpoint": str(checkpoint),
        "weights_sha256": weights_sha,
        "config_sha256": sha256(config),
        "norm_stats_sha256": sha256(norm),
        "manifest_sha256": sha256(manifest_path) if manifest_path.is_file() else None,
    }


def distillation_identity(contract: dict, arm: str, noise_seed: int) -> str:
    # Validate the seed now, rather than on the first request.
    paired_noise_key("identity-validation", noise_seed)
    return canonical_digest(
        {
            "runtime": "pi05-pytorch-distillation",
            "checkpoint": {
                key: contract[key]
                for key in (
                    "weights_sha256",
                    "config_sha256",
                    "norm_stats_sha256",
                    "manifest_sha256",
                )
            },
            "arm": arm,
            "sampling_steps": ARMS[arm],
            "noise_protocol": NOISE_PROTOCOL,
            "noise_seed": noise_seed,
            "noise_numpy_version": np.__version__,
        }
    )


def _data_config(checkpoint: Path):
    from openpi.training.config import AssetsConfig, get_config

    train = get_config("pi05_libero")
    factory = dataclasses.replace(
        train.data,
        assets=AssetsConfig(
            assets_dir=str(checkpoint / "assets"), asset_id="physical-intelligence/libero"
        ),
    )
    data = factory.create(checkpoint / "assets", train.model)
    if data.norm_stats is None:
        raise ValueError("PI0.5 evaluation normalization assets are missing")
    return train, data


class _StudentSampler:
    def __init__(self, adapter):
        adapter.assert_target_time(trained=True)
        self.adapter = adapter.eval()

    def to(self, _device):
        return self

    def eval(self):
        self.adapter.eval()
        return self

    def sample_actions(self, device, observation, *, noise=None, **kwargs):
        if kwargs:
            raise ValueError(f"Unexpected SnapFlow sampling options: {sorted(kwargs)}")
        if noise is None:
            raise ValueError("SnapFlow evaluation requires explicit paired noise")
        import torch

        mask = torch.ones_like(noise, dtype=torch.bool, device=device)
        return self.adapter.inference_action(
            observation=observation, initial_noise=noise, action_mask=mask
        )


def _load_model(checkpoint: Path, arm: str, device: str):
    from dexinf.distill.pi05_runner import fix_precision, load_student
    from dexinf.models.pi05.snapflow import PI05DistillationAdapter
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from safetensors.torch import load_model

    if arm == "snapflow_student":
        model = _StudentSampler(load_student(checkpoint, device=device))
    else:
        config = PI05DistillationAdapter._config(None, checkpoint)
        model = PI0Pytorch(config)
        missing, unexpected = load_model(
            model, str(checkpoint / "model.safetensors"), strict=True, device="cpu"
        )
        if missing or unexpected:
            raise ValueError(f"Original PI0.5 load differed: {missing=} {unexpected=}")
        model.to(device).eval()
    fix_precision()
    return model


def _policy(checkpoint: Path, arm: str, device: str):
    from openpi.policies.policy import Policy
    from openpi import transforms

    _, data = _data_config(checkpoint)
    model = _load_model(checkpoint, arm, device)
    kwargs = {} if arm == "snapflow_student" else {"num_steps": ARMS[arm]}
    return Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(None),
            *data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ],
        output_transforms=[
            *data.model_transforms.outputs,
            transforms.Unnormalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.data_transforms.outputs,
        ],
        sample_kwargs=kwargs,
        is_pytorch=True,
        pytorch_device=device,
    )


class DistillationReference:
    """One explicit T10, naive-N1, or trained-student evaluation arm."""

    def __init__(self, checkpoint, *, arm: str, noise_seed: int, device="cuda"):
        checkpoint = Path(checkpoint).expanduser().resolve()
        contract = checkpoint_contract(checkpoint, arm)
        self._identity = distillation_identity(contract, arm, noise_seed)
        self.arm, self.noise_seed = arm, noise_seed
        self.policy = _policy(checkpoint, arm, device)
        self.lock = threading.RLock()
        self.capabilities = {
            "schema_version": 1,
            "model_id": "pi05-libero",
            "family": "pi05",
            "variant": "snapflow1" if arm == "snapflow_student" else "base",
            "cameras": list(CAMERAS),
            "state_dim": 8,
            "action_dim": 7,
            "chunk_size": 10,
            "batch_size": 1,
            "bundle_sha256": self._identity,
            "candidate": True,
            "runtime": "pi05-pytorch-distillation",
            "evaluation_arm": arm,
            "sampling_steps": ARMS[arm],
            "noise_mode": "request_local",
            "noise_protocol": NOISE_PROTOCOL,
            "noise_seed": noise_seed,
            "noise_numpy_version": np.__version__,
            "checkpoint_identity": contract,
        }

    @property
    def identity(self):
        return self._identity

    def infer(self, request: dict) -> dict:
        if not isinstance(request, dict):
            raise ValueError("Inference request must be an object")
        if request.get("expected_bundle_sha256") not in (None, self._identity):
            raise ValueError("PI0.5 distillation runtime identity mismatch")
        request_id = request.get("request_id")
        noise, noise_sha = paired_noise(request_id, self.noise_seed)
        observation = upstream_observation(request)
        start = time.perf_counter()
        with self.lock:
            output = self.policy.infer(observation, noise=noise)
        elapsed = (time.perf_counter() - start) * 1000
        actions = np.asarray(output["actions"], dtype=np.float32)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise RuntimeError("PI0.5 distillation arm returned invalid actions")
        return {
            "schema_version": 1,
            "model_id": "pi05-libero",
            "bundle_sha256": self._identity,
            "actions": actions.tolist(),
            "shape": [10, 7],
            "timings": {"policy_wall_ms": elapsed},
            "request_id": request_id,
            "noise_sha256": noise_sha,
        }

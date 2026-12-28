"""Compare the official PI0.5 PyTorch conversion against a fixed-noise JAX fixture."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(actual: np.ndarray, expected: np.ndarray) -> dict:
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("PI0.5 converted model returned an invalid action tensor")
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {
        "max_abs": float(error.max()),
        "mean_abs": float(error.mean()),
        "p99_abs": float(np.percentile(error, 99)),
        "per_action_dim_max_abs": [float(value) for value in error.max(axis=0)],
    }


def run(
    checkpoint: Path,
    source_checkpoint: Path,
    fixture: Path,
    upstream_source: Path,
    out: Path,
    *,
    device: str = "cuda:0",
    precision_mode: str = "upstream",
) -> dict:
    import jax
    import torch

    from openpi.models import model as model_types
    from openpi.policies import policy_config
    from openpi.training import config as training_config
    from dexinf.models import get_definition
    from dexinf.models.pi05.upstream import verify_lerobot, verify_tokenizer, verify_upstream
    import lerobot
    from dexinf.models.pi05.building.verify_conversion import verify_conversion

    source_sha = verify_upstream(upstream_source, get_definition("pi05-libero"))
    lerobot_sha = verify_lerobot(Path(lerobot.__file__).resolve().parents[1])
    tokenizer_sha = verify_tokenizer()
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        raise RuntimeError("PI0.5 PyTorch parity requires a CUDA target")
    weight = checkpoint / "model.safetensors"
    if not weight.is_file() or not (checkpoint / "assets").is_dir():
        raise ValueError("Converted checkpoint lacks weights or norm assets")
    conversion_manifest = checkpoint / "dexinfer-pi05-conversion.json"
    conversion = verify_conversion(source_checkpoint, checkpoint, upstream_source)
    weight_sha = sha256_file(weight)
    with np.load(fixture, allow_pickle=False) as data:
        observation = {
            "observation/image": data["base_image"],
            "observation/wrist_image": data["wrist_image"],
            "observation/state": data["state"],
            "prompt": str(data["prompt"]),
        }
        noise = data["noise"]
        expected_normalized = data["normalized_actions"]
        expected_actions = data["actions"]
        expected_transformed = {
            key.removeprefix("transformed/"): data[key]
            for key in data.files
            if key.startswith("transformed/")
        }
    if noise.shape != (10, 32) or noise.dtype != np.float32:
        raise ValueError("JAX parity fixture has the wrong noise contract")

    config = training_config.get_config("pi05_libero")
    # Conversion parity should use the eager model. torch.compile changes the
    # execution path and incurs compilation unrelated to weight correctness.
    config = dataclasses.replace(
        config, model=dataclasses.replace(config.model, pytorch_compile_mode=None)
    )
    policy = policy_config.create_trained_policy(
        config, checkpoint, sample_kwargs={"num_steps": 10}, pytorch_device=device
    )
    if precision_mode == "strict":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    elif precision_mode != "upstream":
        raise ValueError(f"Unknown PyTorch precision mode: {precision_mode}")
    transformed = policy._input_transform(observation.copy())
    for key, expected in expected_transformed.items():
        current = transformed
        for component in key.split("/"):
            current = current[component]
        actual = np.asarray(current)
        if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
            raise ValueError(f"Converted PI0.5 preprocessing differs at {key}")
    batched = jax.tree.map(
        lambda value: torch.from_numpy(np.asarray(value).copy()).to(device)[None, ...], transformed
    )
    model_input = model_types.Observation.from_dict(batched)
    model_noise = torch.from_numpy(noise.copy()).to(device)[None, ...]
    with torch.inference_mode():
        start = time.perf_counter()
        normalized = (
            policy._sample_actions(device, model_input, num_steps=10, noise=model_noise)[0]
            .detach()
            .cpu()
            .numpy()
        )
        model_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        actions = np.asarray(policy.infer(observation, noise=noise)["actions"])
        policy_ms = (time.perf_counter() - start) * 1000
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "upstream_source_sha256": source_sha,
        "lerobot_python_source_sha256": lerobot_sha,
        "paligemma_tokenizer_sha256": tokenizer_sha,
        "source_model_sha256": conversion["source_model_sha256"],
        "conversion_manifest_sha256": sha256_file(conversion_manifest),
        "pytorch_weight_sha256": weight_sha,
        "jax_fixture_sha256": sha256_file(fixture),
        "transformed_inputs_exact": bool(expected_transformed),
        "transformed_input_count": len(expected_transformed),
        "device": device,
        "torch_version": torch.__version__,
        "precision_mode": precision_mode,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "model_ms_first_eager": model_ms,
        "policy_ms_second_eager": policy_ms,
        "normalized_actions": compare(normalized, expected_normalized),
        "final_actions": compare(actions, expected_actions),
        "pytorch_normalized_sha256": hashlib.sha256(normalized.tobytes()).hexdigest(),
        "pytorch_final_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--upstream-source", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision-mode", choices=("upstream", "strict"), default="upstream")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(
        args.checkpoint,
        args.source_checkpoint,
        args.fixture,
        args.upstream_source,
        args.out,
        device=args.device,
        precision_mode=args.precision_mode,
    )
    print({key: result[key] for key in ("normalized_actions", "final_actions")})

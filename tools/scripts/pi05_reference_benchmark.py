"""Synchronized PI0.5 LIBERO latency baseline using the pinned openpi policy.

Run in an environment with openpi installed and a verified local Orbax checkpoint.
This measures one model call and one complete in-process policy call separately.
It is not a closed-loop task-quality evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (
        position - lower
    )


def flatten_inputs(value: dict, prefix: str = "transformed") -> dict:
    if isinstance(value, dict):
        return {
            key: array
            for name, child in value.items()
            for key, array in flatten_inputs(child, f"{prefix}/{name}").items()
        }
    if value is None:
        return {}
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise ValueError(f"Unsupported transformed PI0.5 input: {prefix}")
    return {prefix: array}


def run(
    checkpoint: Path,
    warmups: int,
    samples: int,
    upstream_commit: str,
    fixture_out: Path | None,
    noise_mode: str = "fixed",
    input_seed: int = 7,
    prompt: str = "pick up the red block",
    observation_path: Path | None = None,
) -> dict:
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_types
    from openpi.policies import policy_config
    from openpi.training import config as training_config
    from dexinf.models import get_definition, resolve_model
    from dexinf.models.pi05.upstream import verify_upstream
    from dexinf.models.pi05.upstream import verify_lerobot, verify_tokenizer
    import lerobot

    definition = get_definition("pi05-libero")
    if upstream_commit != definition["upstream_commit"]:
        raise RuntimeError("Requested openpi commit differs from registered PI0.5 reference")
    source_root = Path(training_config.__file__).resolve().parents[3]
    source_fingerprint = verify_upstream(source_root, definition)
    lerobot_fingerprint = verify_lerobot(Path(lerobot.__file__).resolve().parents[1])
    tokenizer_fingerprint = verify_tokenizer()
    checkpoint_source = resolve_model(checkpoint)
    if checkpoint_source.model_id != "pi05-libero":
        raise RuntimeError("The reference checkpoint is not pi05-libero")

    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("PI0.5 GPU benchmark requires a visible JAX GPU")
    config = training_config.get_config("pi05_libero")
    if not (
        config.model.pi05
        and config.model.action_horizon == 10
        and config.model.action_dim == 32
        and config.model.discrete_state_input is False
    ):
        raise RuntimeError("Unexpected upstream pi05_libero model contract")
    policy = policy_config.create_trained_policy(
        config, checkpoint, sample_kwargs={"num_steps": 10}
    )
    rng = np.random.default_rng(input_seed)
    if observation_path is None:
        observation = {
            "observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": np.zeros(8, dtype=np.float64),
            "prompt": prompt,
        }
    else:
        with np.load(observation_path, allow_pickle=False) as archive:
            observation = {
                "observation/image": archive["base_image"].copy(),
                "observation/wrist_image": archive["wrist_image"].copy(),
                "observation/state": archive["state"].copy(),
                "prompt": str(archive["prompt"]),
            }
        if (
            any(
                observation[name].shape != (224, 224, 3) or observation[name].dtype != np.uint8
                for name in ("observation/image", "observation/wrist_image")
            )
            or observation["observation/state"].shape != (8,)
            or not observation["prompt"].strip()
        ):
            raise ValueError("PI0.5 benchmark observation geometry differs")
    noise = rng.standard_normal((10, 32)).astype(np.float32)
    transformed = policy._input_transform(observation.copy())
    batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], transformed)
    model_input = model_types.Observation.from_dict(batched)
    model_noise = jnp.asarray(noise)[None, ...]
    key = jax.random.key(input_seed)

    def model_call() -> np.ndarray:
        nonlocal key
        key, sample_key = jax.random.split(key)
        kwargs = {"noise": model_noise} if noise_mode == "fixed" else {}
        output = policy._sample_actions(sample_key, model_input, num_steps=10, **kwargs)
        return np.asarray(output)

    def policy_call() -> np.ndarray:
        kwargs = {"noise": noise} if noise_mode == "fixed" else {}
        return np.asarray(policy.infer(observation, **kwargs)["actions"])

    for _ in range(warmups):
        model_call()
        policy_call()
    model_ms, policy_ms = [], []
    for _ in range(samples):
        start = time.perf_counter()
        normalized = model_call()
        model_ms.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        actions = policy_call()
        policy_ms.append((time.perf_counter() - start) * 1000)
    if (
        normalized.shape != (1, 10, 32)
        or actions.shape != (10, 7)
        or not np.isfinite(normalized).all()
        or not np.isfinite(actions).all()
    ):
        raise RuntimeError("PI0.5 produced an invalid action chunk")
    fixture_record = None
    if noise_mode == "fixed":
        if fixture_out is None:
            raise ValueError("Fixed-noise benchmark requires a fixture path")
        fixture_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            fixture_out,
            base_image=observation["observation/image"],
            wrist_image=observation["observation/wrist_image"],
            state=observation["observation/state"],
            prompt=np.asarray(observation["prompt"]),
            noise=noise,
            normalized_actions=normalized[0],
            actions=actions,
            **flatten_inputs(transformed),
        )
        fixture_record = {
            "path": str(fixture_out),
            "sha256": hashlib.sha256(fixture_out.read_bytes()).hexdigest(),
        }
    manifest = checkpoint / "dexinfer-source-manifest.json"
    return {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "upstream_commit": upstream_commit,
        "upstream_source_tree_sha256": source_fingerprint,
        "lerobot_python_tree_sha256": lerobot_fingerprint,
        "paligemma_tokenizer_sha256": tokenizer_fingerprint,
        "checkpoint": str(checkpoint),
        "source_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model_sha256": checkpoint_source.identity["model_sha256"],
        "fixture": fixture_record,
        "host": platform.node(),
        "jax_devices": [str(device) for device in jax.devices()],
        "contract": {
            "model_id": "pi05-libero",
            "steps": 10,
            "action_horizon": 10,
            "internal_action_dim": 32,
            "output_action_dim": 7,
            "images": 2,
            "resolution": [224, 224],
            "batch": 1,
        },
        "protocol": {
            "warmups": warmups,
            "samples": samples,
            "input_seed": input_seed,
            "prompt": observation["prompt"],
            "noise_mode": noise_mode,
            "serial": True,
            "observation_sha256": (
                None
                if observation_path is None
                else hashlib.sha256(observation_path.read_bytes()).hexdigest()
            ),
        },
        "model_ms": {
            "p50": percentile(model_ms, 0.5),
            "p99": percentile(model_ms, 0.99),
            "samples": model_ms,
        },
        "policy_ms": {
            "p50": percentile(policy_ms, 0.5),
            "p99": percentile(policy_ms, 0.99),
            "samples": policy_ms,
        },
        "normalized_actions_sha256": hashlib.sha256(normalized.tobytes()).hexdigest(),
        "api_actions_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture-out", type=Path)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--noise-mode", choices=("fixed", "sampled"), default="fixed")
    parser.add_argument("--input-seed", type=int, default=7)
    parser.add_argument("--prompt", default="pick up the red block")
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--upstream-commit", required=True)
    args = parser.parse_args()
    if args.warmups < 1 or args.samples < 1:
        parser.error("warmups and samples must be positive")
    if args.input_seed < 0 or not args.prompt.strip():
        parser.error("input seed must be nonnegative and prompt nonempty")
    fixture_out = (
        (args.fixture_out or args.out.with_suffix(".npz")) if args.noise_mode == "fixed" else None
    )
    result = run(
        args.checkpoint,
        args.warmups,
        args.samples,
        args.upstream_commit,
        fixture_out,
        args.noise_mode,
        args.input_seed,
        args.prompt,
        args.observation,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("model_ms", "policy_ms")}, indent=2)[:500])

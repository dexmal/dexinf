#!/usr/bin/env python3
"""Benchmark PI0.5 distillation arms at explicit Model or HTTP API boundaries."""

from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import time
from urllib.parse import urlsplit

import numpy as np

from dexinf.models.pi05.distillation_inference import (
    ARMS,
    NOISE_PROTOCOL,
    DistillationReference,
    checkpoint_contract,
    distillation_identity,
    paired_noise,
    validate_paired_noise_hash,
)
from dexinf.models.pi05.reference import upstream_observation


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value) -> str:
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


def summarize(samples: list[float]) -> dict:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Latency samples must be a nonempty finite positive vector")
    p50, p99 = np.percentile(values, [50, 99], method="linear")
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "p50_ms": float(p50),
        "p99_ms": float(p99),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "percentile_method": "numpy.percentile(method=linear)",
    }


def request_ids(request_id: str, phase: str, count: int) -> list[str]:
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("Fixed request must contain a nonempty request_id")
    if phase not in {"warmup", "sample"} or count < 0:
        raise ValueError("Invalid latency request sequence")
    return [f"{request_id}/latency/{phase}/{index:04d}" for index in range(count)]


def validate_capabilities(value: dict, *, arm: str, identity: str, seed: int) -> None:
    expected = {
        "bundle_sha256": identity,
        "runtime": "pi05-pytorch-distillation",
        "sampling_steps": ARMS[arm],
        "noise_mode": "request_local",
        "noise_protocol": NOISE_PROTOCOL,
        "noise_seed": seed,
    }
    if not isinstance(value, dict) or any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Service capabilities differ from the frozen latency contract")


def validate_api_response(
    value: dict, *, identity: str, request_id: str, expected_noise_sha256: str
) -> np.ndarray:
    if not isinstance(value, dict) or (
        value.get("schema_version") != 1
        or value.get("model_id") != "pi05-libero"
        or value.get("bundle_sha256") != identity
        or value.get("request_id") != request_id
        or value.get("shape") != [10, 7]
    ):
        raise ValueError("API response identity or shape differs")
    validate_paired_noise_hash(value.get("noise_sha256"), expected_noise_sha256)
    actions = np.asarray(value.get("actions"), dtype=np.float32)
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError("API response actions are invalid")
    return actions


def _connection(endpoint: str, timeout: float):
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("Endpoint must be an HTTP(S) origin without a path")
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return cls(parsed.hostname, port, timeout=timeout)


def _http_json(
    endpoint: str, method: str, path: str, payload: dict | None, timeout: float, *, timed: bool
) -> tuple[dict, float | None]:
    # Payload construction and image encoding are deliberately outside this function. For
    # timed POSTs, JSON serialization, a fresh TCP connection, request, response body read,
    # and response JSON parsing are all inside the interval.
    start = time.perf_counter_ns() if timed else None
    body = (
        None
        if payload is None
        else json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    )
    connection = _connection(endpoint, timeout)
    try:
        headers = (
            {}
            if body is None
            else {"Content-Type": "application/json", "Content-Length": str(len(body))}
        )
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        status = response.status
        value = json.loads(raw)
    finally:
        connection.close()
    elapsed = (time.perf_counter_ns() - start) / 1e6 if timed else None
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {value}")
    return value, elapsed


def _tensor_tree_hash(value) -> str:
    import torch

    digest = hashlib.sha256()

    def visit(node, name):
        if isinstance(node, torch.Tensor):
            tensor = node.detach().cpu().contiguous()
            digest.update(name.encode() + b"\0" + str(tensor.dtype).encode() + b"\0")
            digest.update(json.dumps(list(tensor.shape)).encode() + b"\0")
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        elif dataclasses.is_dataclass(node):
            for field in dataclasses.fields(node):
                visit(getattr(node, field.name), f"{name}.{field.name}")
        elif isinstance(node, dict):
            for key in sorted(node):
                visit(node[key], f"{name}[{key!r}]")
        elif node is None:
            digest.update(name.encode() + b"=None\0")
        else:
            raise TypeError(f"Unsupported prepared observation leaf at {name}: {type(node)}")

    visit(value, "observation")
    return digest.hexdigest()


def _clone_tree(value, device=None):
    import jax
    import torch

    def clone(leaf):
        if not isinstance(leaf, torch.Tensor):
            return leaf
        result = leaf.detach().cpu().clone()
        return result if device is None else result.to(device)

    return jax.tree.map(clone, value)


def _normalized_call(sample_actions, device_arg, cpu_observation, noise: np.ndarray, kwargs: dict):
    import torch

    if noise.shape != (10, 32) or noise.dtype != np.float32:
        raise ValueError("Model latency requires fresh full (10,32) float32 noise")
    observation = _clone_tree(cpu_observation, device=device_arg)
    model_noise = torch.from_numpy(noise.copy()).to(device_arg)[None, ...]
    output = sample_actions(device_arg, observation, noise=model_noise, **kwargs)
    # The caller stops its timer immediately after this synchronizing CPU copy. Shape,
    # dtype, finiteness, and hashes are audit work outside the Model interval.
    return output[0].detach().cpu()


def _validate_normalized(normalized) -> None:
    import torch

    if (
        tuple(normalized.shape) != (10, 32)
        or normalized.dtype != torch.float32
        or not torch.isfinite(normalized).all().item()
    ):
        raise RuntimeError("Prepared Model call returned invalid FP32 normalized actions")


def _validate_final_action_pair(
    baseline: np.ndarray, observed: np.ndarray, *, context: str
) -> None:
    """Require exact equality at Policy's post-transform action boundary.

    OpenPI's quantile Unnormalize combines FP32 model output with FP64 statistics, so
    this boundary is legitimately FP64.  The HTTP reference casts it to FP32 later;
    the Model-boundary inertness check must preserve the Policy dtype rather than
    imposing the later HTTP dtype.
    """
    baseline = np.asarray(baseline)
    observed = np.asarray(observed)
    expected_shape = (10, 7)
    expected_dtype = np.dtype(np.float64)
    baseline_finite = bool(
        np.issubdtype(baseline.dtype, np.floating) and np.isfinite(baseline).all()
    )
    observed_finite = bool(
        np.issubdtype(observed.dtype, np.floating) and np.isfinite(observed).all()
    )
    valid_baseline = (
        baseline.shape == expected_shape and baseline.dtype == expected_dtype and baseline_finite
    )
    valid_observed = (
        observed.shape == expected_shape and observed.dtype == expected_dtype and observed_finite
    )
    same_shape = observed.shape == baseline.shape
    same_dtype = observed.dtype == baseline.dtype
    bitwise_equal = same_shape and same_dtype and observed.tobytes() == baseline.tobytes()
    if not (valid_baseline and valid_observed and bitwise_equal):
        mismatch_count = None
        if same_shape and same_dtype:
            left = np.frombuffer(np.ascontiguousarray(baseline).tobytes(), dtype=np.uint8)
            right = np.frombuffer(np.ascontiguousarray(observed).tobytes(), dtype=np.uint8)
            mismatch_count = int(np.count_nonzero(left != right))
        raise RuntimeError(
            f"{context}: expected_shape={expected_shape}, expected_dtype={expected_dtype}, "
            f"baseline_shape={baseline.shape}, "
            f"observed_shape={observed.shape}, baseline_dtype={baseline.dtype}, "
            f"observed_dtype={observed.dtype}, baseline_finite={baseline_finite}, "
            f"observed_finite={observed_finite}, "
            f"bitwise_equal={bitwise_equal}, differing_bytes={mismatch_count}"
        )


def run_model(args, request: dict, contract: dict, identity: str) -> dict:
    import torch

    reference = DistillationReference(
        args.checkpoint, arm=args.arm, noise_seed=args.noise_seed, device=args.device
    )
    if reference.identity != identity:
        raise ValueError("Loaded Model identity differs from the frozen checkpoint contract")
    policy = reference.policy
    fixed_noise, fixed_noise_sha = paired_noise(request["request_id"], args.noise_seed)

    # Establish that observing the actual Policy boundary is inert, and capture the exact
    # Observation and normalized output produced by that boundary once outside timing.
    baseline = np.asarray(
        policy.infer(upstream_observation(request), noise=fixed_noise.copy())["actions"]
    )
    original = policy._sample_actions
    captured = {}

    def capture(device_arg, observation, **kwargs):
        if captured:
            raise RuntimeError("Fixed capture invoked _sample_actions more than once")
        if "noise" not in kwargs:
            raise RuntimeError("Fixed capture did not receive explicit paired noise")
        captured["device"] = device_arg
        captured["observation"] = _clone_tree(observation)
        captured["noise"] = kwargs["noise"].detach().cpu().clone()
        captured["kwargs"] = {key: value for key, value in kwargs.items() if key != "noise"}
        output = original(device_arg, observation, **kwargs)
        captured["normalized"] = output.detach().cpu().clone()
        return output

    policy._sample_actions = capture
    try:
        observed = np.asarray(
            policy.infer(upstream_observation(request), noise=fixed_noise.copy())["actions"]
        )
    finally:
        policy._sample_actions = original
    _validate_final_action_pair(
        baseline, observed, context="Capturing the Model boundary changed final actions"
    )
    if captured.get("device") != args.device:
        raise RuntimeError("Captured Policy device differs from requested device")
    captured_noise = captured["noise"]
    if (
        tuple(captured_noise.shape) != (1, 10, 32)
        or captured_noise.dtype != torch.float32
        or captured_noise[0].numpy().tobytes() != fixed_noise.tobytes()
    ):
        raise RuntimeError("Captured Policy noise differs from fixed request-local noise")
    if any(not isinstance(value, (bool, int, float, str)) for value in captured["kwargs"].values()):
        raise TypeError("Captured Model kwargs are not immutable scalars")
    cpu_observation = captured["observation"]
    observation_hash_before = _tensor_tree_hash(cpu_observation)
    prepared_fixed = _normalized_call(
        original, args.device, cpu_observation, fixed_noise.copy(), captured["kwargs"]
    )
    captured_normalized = captured["normalized"][0]
    _validate_normalized(prepared_fixed)
    _validate_normalized(captured_normalized)
    if (
        prepared_fixed.dtype != captured_normalized.dtype
        or prepared_fixed.numpy().tobytes() != captured_normalized.numpy().tobytes()
    ):
        raise RuntimeError(
            "Prepared Model fixed output differs bitwise from captured Policy output"
        )

    warmup_ids = request_ids(request["request_id"], "warmup", args.warmups)
    sample_ids = request_ids(request["request_id"], "sample", args.samples)
    for request_id in warmup_ids:
        noise, _ = paired_noise(request_id, args.noise_seed)
        normalized = _normalized_call(
            original, args.device, cpu_observation, noise, captured["kwargs"]
        )
        _validate_normalized(normalized)
    elapsed, action_hashes, noise_hashes = [], [], []
    for request_id in sample_ids:
        start = time.perf_counter_ns()
        noise, noise_hash = paired_noise(request_id, args.noise_seed)
        normalized = _normalized_call(
            original, args.device, cpu_observation, noise, captured["kwargs"]
        )
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        _validate_normalized(normalized)
        noise_hashes.append(noise_hash)
        action_hashes.append(array_sha256(normalized.numpy()))
    post_prepared = _normalized_call(
        original, args.device, cpu_observation, fixed_noise.copy(), captured["kwargs"]
    )
    _validate_normalized(post_prepared)
    post_final = np.asarray(
        policy.infer(upstream_observation(request), noise=fixed_noise.copy())["actions"]
    )
    if (
        post_prepared.dtype != captured_normalized.dtype
        or tuple(post_prepared.shape) != tuple(captured_normalized.shape)
        or post_prepared.numpy().tobytes() != captured_normalized.numpy().tobytes()
    ):
        raise RuntimeError(
            "Post-timing prepared fixed output differs from captured normalized output"
        )
    _validate_final_action_pair(
        baseline,
        post_final,
        context="Post-timing full Policy fixed output differs from original output",
    )
    observation_hash_after = _tensor_tree_hash(cpu_observation)
    if observation_hash_after != observation_hash_before:
        raise RuntimeError("Prepared host Observation changed during Model timing")
    properties = torch.cuda.get_device_properties(torch.device(args.device))
    parameter_owner = policy._model
    if not hasattr(parameter_owner, "parameters") and hasattr(parameter_owner, "adapter"):
        parameter_owner = parameter_owner.adapter
    if not hasattr(parameter_owner, "parameters"):
        raise TypeError("Loaded Policy model does not expose parameter dtype provenance")
    parameter_dtypes = Counter(str(parameter.dtype) for parameter in parameter_owner.parameters())
    return {
        "boundary": "Model",
        "boundary_definition": "paired_noise (including noise validation and noise hashing) + fresh CPU Observation leaf clones + Observation/noise upload + _sample_actions + normalized (10,32) CPU synchronization; normalized-output validation and action hashing follow timer stop",
        "raw_ms": elapsed,
        "summary": summarize(elapsed),
        "sample_request_ids_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
        "noise_sha256": noise_hashes,
        "normalized_actions_sha256": action_hashes,
        "fixed_parity": {
            "noise_sha256": fixed_noise_sha,
            "final_actions_sha256": array_sha256(baseline),
            "normalized_actions_sha256": array_sha256(prepared_fixed.numpy()),
            "capture_preserved_final_actions_bitwise": True,
            "capture_received_fixed_noise_bitwise": True,
            "prepared_matches_captured_normalized_bitwise": True,
            "post_timing_prepared_matches_captured_normalized_bitwise": True,
            "post_timing_full_policy_matches_original_final_bitwise": True,
            "host_observation_unchanged": True,
            "host_observation_sha256": observation_hash_before,
        },
        "runtime": {
            "torch_version": torch.__version__,
            "torch_compiled_cuda": torch.version.cuda,
            "default_dtype": str(torch.get_default_dtype()),
            "parameter_dtypes": dict(parameter_dtypes),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "device": args.device,
            "device_name": properties.name,
            "device_total_memory": properties.total_memory,
            "device_capability": list(torch.cuda.get_device_capability(torch.device(args.device))),
        },
    }


def run_api(args, request: dict, contract: dict, identity: str) -> dict:
    if not args.expected_identity:
        raise ValueError("API mode requires --expected-identity")
    if args.expected_identity != identity:
        raise ValueError("Expected API identity differs from independent checkpoint identity")
    capabilities, _ = _http_json(args.endpoint, "GET", "/v1/model", None, args.timeout, timed=False)
    validate_capabilities(capabilities, arm=args.arm, identity=identity, seed=args.noise_seed)
    warmup_ids = request_ids(request["request_id"], "warmup", args.warmups)
    sample_ids = request_ids(request["request_id"], "sample", args.samples)

    def invoke(request_id):
        payload = dict(request)
        payload["request_id"] = request_id
        payload["expected_bundle_sha256"] = identity
        _, expected_noise = paired_noise(request_id, args.noise_seed)
        value, elapsed = _http_json(
            args.endpoint, "POST", "/v1/infer", payload, args.timeout, timed=True
        )
        actions = validate_api_response(
            value, identity=identity, request_id=request_id, expected_noise_sha256=expected_noise
        )
        return elapsed, actions, expected_noise

    for request_id in warmup_ids:
        invoke(request_id)
    elapsed, action_hashes, noise_hashes = [], [], []
    for request_id in sample_ids:
        duration, actions, noise_hash = invoke(request_id)
        elapsed.append(duration)
        action_hashes.append(array_sha256(actions))
        noise_hashes.append(noise_hash)
    return {
        "boundary": "API",
        "boundary_definition": "pre-encoded fixed JSON serialization + new TCP connection + POST + response read/JSON parse; RGB encoding excluded",
        "raw_ms": elapsed,
        "summary": summarize(elapsed),
        "sample_request_ids_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
        "noise_sha256": noise_hashes,
        "actions_sha256": action_hashes,
        "capabilities": capabilities,
        "server_policy_wall_ms_usage": "not used as a latency measurement because it may include lock wait",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("model", "api"))
    parser.add_argument("--arm", required=True, choices=tuple(ARMS))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--fixed-request", required=True, type=Path)
    parser.add_argument("--noise-seed", required=True, type=int)
    parser.add_argument("--expected-identity")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--endpoint")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--warmups", type=int, default=50)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.warmups < 0 or args.samples < 1 or args.timeout <= 0:
        raise ValueError("Invalid warmup/sample/timeout count")
    if args.mode == "api" and not args.endpoint:
        raise ValueError("API mode requires --endpoint")
    if args.mode == "model" and args.endpoint:
        raise ValueError("Model mode does not accept --endpoint")
    request = json.loads(args.fixed_request.read_text())
    # This validates the already encoded request without placing decoding or RGB encoding in
    # either timed boundary.
    upstream_observation(request)
    contract = checkpoint_contract(args.checkpoint, args.arm)
    identity = distillation_identity(contract, args.arm, args.noise_seed)
    if args.mode == "model" and args.expected_identity not in {None, identity}:
        raise ValueError("Expected Model identity differs from independent checkpoint identity")
    result = (
        run_model(args, request, contract, identity)
        if args.mode == "model"
        else run_api(args, request, contract, identity)
    )
    result.update(
        {
            "schema_version": 1,
            "status": "passed",
            "arm": args.arm,
            "sampling_steps": ARMS[args.arm],
            "warmups": args.warmups,
            "samples": args.samples,
            "noise_protocol": NOISE_PROTOCOL,
            "noise_seed": args.noise_seed,
            "fixed_request_sha256": file_sha256(args.fixed_request),
            "fixed_request_id": request["request_id"],
            "checkpoint_contract": contract,
            "identity": identity,
            "script_sha256": file_sha256(Path(__file__)),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "thread_environment": {
                key: os.environ.get(key)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

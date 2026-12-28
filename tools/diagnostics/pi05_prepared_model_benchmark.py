"""Time one contiguous PI0.5 model call with prepared, resident inputs.

The frozen candidate implementation is unchanged. A local frontend wrapper
reuses prepared tensors and measures from their return to normalized action
arrival on the CPU, before output transforms. This is Python/ctypes Model
latency, not Rust Model latency or a sum of separately timed phases.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from dexinf.artifacts import canonical_digest
from dexinf.models.pi05.candidate_bundle import verify_candidate_bundle
from dexinf.models.pi05.reference import upstream_observation
from tools.scripts.pi05_candidate_dead_output_action_parity import _request
from tools.scripts.pi05_candidate_native_server import Pi05CandidateNative


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_inventory(value) -> list[dict]:
    if isinstance(value, (tuple, list)):
        return [row for child in value for row in tensor_inventory(child)]
    array = value.detach().cpu().numpy()
    return [
        {
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    ]


@contextmanager
def prepared_interval(backend, transformed, inputs):
    frontend = backend.frontend
    original = frontend.input, frontend.model_inputs, frontend.output
    state = {}

    def input_ready(observation):
        return transformed

    def model_ready(value, *, device):
        if value is not transformed or device != backend.device:
            raise ValueError("PI0.5 prepared-input boundary differs")
        if "started" in state:
            raise ValueError("PI0.5 Model interval started twice")
        backend.torch.cuda.synchronize(device)
        state["started"] = time.perf_counter()
        return inputs

    def output_ready(normalized):
        # _infer has already synchronized the result through .cpu().numpy().
        # Stop before copying, validation, or the original output transform.
        stopped = time.perf_counter()
        if "started" not in state or "model_ms" in state:
            raise ValueError("PI0.5 Model interval missing or duplicated")
        state["model_ms"] = (stopped - state.pop("started")) * 1000
        state["normalized"] = np.asarray(normalized).copy()
        return original[2](normalized)

    frontend.input, frontend.model_inputs, frontend.output = (
        input_ready,
        model_ready,
        output_ready,
    )
    try:
        yield state
    finally:
        frontend.input, frontend.model_inputs, frontend.output = original


def run(
    bundle: Path, observation: Path, noise: Path | None, *, device: str, warmups: int, samples: int
) -> dict:
    if warmups < 3 or samples < 20:
        raise ValueError("Use at least three warmups and twenty samples")
    manifest = verify_candidate_bundle(bundle)
    backend = Pi05CandidateNative(
        bundle / "model",
        bundle / "vision/pi05-vision.ts",
        bundle / "vision/report.json",
        bundle / "native",
        device=device,
        noise_path=noise,
        prefix_execution="device_kv",
        expert_execution="full_graph",
    )
    try:
        request = _request(observation)
        for _ in range(warmups):
            backend.infer(request)
        baseline_normalized = []
        original_output = backend.frontend.output

        def capture(normalized):
            baseline_normalized.append(np.asarray(normalized).copy())
            return original_output(normalized)

        backend.frontend.output = capture
        try:
            baseline = backend.infer(request)
        finally:
            backend.frontend.output = original_output
        if len(baseline_normalized) != 1:
            raise ValueError("PI0.5 baseline has no unique normalized output")
        transformed = backend.frontend.input(upstream_observation(request))
        inputs = backend.frontend.model_inputs(transformed, device=device)
        before = tensor_inventory(inputs)
        backend.torch.cuda.synchronize(device)
        values, action_hashes, normalized_hashes = [], [], []
        with prepared_interval(backend, transformed, inputs) as interval:
            for index in range(warmups + samples):
                interval.clear()
                response = backend.infer(request)
                if (
                    "started" in interval
                    or "model_ms" not in interval
                    or response["bundle_sha256"] != backend.identity
                ):
                    raise ValueError("PI0.5 Model interval or identity incomplete")
                normalized = interval["normalized"]
                actions = np.asarray(response["actions"], dtype=np.float32)
                if (
                    normalized.shape != (10, 32)
                    or normalized.dtype != np.float32
                    or actions.shape != (10, 7)
                    or not np.isfinite(normalized).all()
                    or not np.isfinite(actions).all()
                ):
                    raise ValueError("PI0.5 model output geometry differs")
                if noise is not None and (
                    not np.array_equal(
                        normalized.view(np.uint32), baseline_normalized[0].view(np.uint32)
                    )
                    or not np.array_equal(
                        actions.view(np.uint32),
                        np.asarray(baseline["actions"], dtype=np.float32).view(np.uint32),
                    )
                ):
                    raise ValueError("Prepared-input instrumentation changed fixed actions")
                if index >= warmups:
                    values.append(interval["model_ms"])
                    normalized_hashes.append(hashlib.sha256(normalized.tobytes()).hexdigest())
                    action_hashes.append(hashlib.sha256(actions.tobytes()).hexdigest())
        if tensor_inventory(inputs) != before:
            raise ValueError("PI0.5 prepared tensors changed during inference")
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("PI0.5 model latency samples invalid")
        return {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-prepared-input-python-ctypes-model-benchmark",
            "runtime_bundle_sha256": backend.identity,
            "runtime_source_map_sha256": canonical_digest(backend.capabilities["source_sha256"]),
            "source_model_sha256": backend.manifest["source_model_sha256"],
            "bundle_content_sha256": manifest["content_sha256"],
            "bundle_manifest_sha256": sha256(bundle / "manifest.json"),
            "observation_sha256": sha256(observation),
            "noise_mode": "sampled" if noise is None else "fixed",
            "fixed_noise_file_sha256": None if noise is None else sha256(noise),
            "fixed_output_bitwise_equal": None if noise is None else True,
            "prepared_inputs_unchanged": True,
            "prepared_inputs": before,
            "device": device,
            "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": backend.capabilities["gpu_name"],
            "prefix_execution": backend.capabilities["prefix_execution"],
            "expert_execution": backend.capabilities["expert_execution"],
            "warmups": warmups,
            "samples": samples,
            "concurrency": 1,
            "model_ms": {
                "p50": float(np.percentile(values, 50)),
                "p99": float(np.percentile(values, 99)),
                "samples": values,
            },
            "normalized_action_sha256": normalized_hashes,
            "action_sha256": action_hashes,
            "timing_contract": "One continuous wall interval from ready GPU model inputs to normalized 10x32 FP32 actions on CPU. Includes three-image vision, text embedding, prefix, KV handoff, noise, ten denoising steps, Python/ctypes overhead and normalized D2H. Excludes input transforms/transfers and output denormalization. The existing sampled-noise D2H recording overhead remains included. No per-stage times are added.",
            "limitations": "Prepared-input candidate Model timing, not Rust Model or closed-loop quality. Compare only against the same observation, GPU, noise mode and sample protocol in JAX prepared-Observation Model measurements. P99 from this small cohort is descriptive.",
            "script_sha256": sha256(Path(__file__).resolve()),
            "closed_loop_quality_claim": False,
        }
    finally:
        backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument(
        "--noise", type=Path, help="Fixed-noise parity run; omit for sampled timing"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    result = run(
        args.bundle,
        args.observation,
        args.noise,
        device=args.device,
        warmups=args.warmups,
        samples=args.samples,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "scope": result["scope"],
                "noise_mode": result["noise_mode"],
                "model_p50_ms": result["model_ms"]["p50"],
            }
        )
    )


if __name__ == "__main__":
    main()

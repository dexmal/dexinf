"""Exercise the actual PI0.5 execution bundle, public CLI and shared HTTP server."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import requests

from dexinf.artifacts import (
    hash_file,
    load_bundle,
    read_json,
    runtime_command,
    runtime_environment,
    runtime_executable,
)


def verify_model(
    model: dict, manifest: dict, digest: str, noise_seed: int | None, *, candidate: bool = True
) -> None:
    """Verify public metadata against the selected PI0.5 execution bundle."""
    runtime = manifest["runtime"]["pi05"]
    sampling = runtime.get("sampling", {})
    sampling_mode = sampling.get("mode", "legacy_euler_t10")
    sampling_steps = sampling.get("diffusion_steps", 10)
    expected = {
        "schema_version": 1,
        "runtime": "pi05-rust-libtorch",
        "family": manifest["family"],
        "variant": manifest["variant"],
        "model_id": manifest["model_id"],
        "target": manifest["target"],
        "plan": manifest["plan"],
        "source_model_sha256": manifest["source"]["model_sha256"],
        "bundle_sha256": digest,
        "candidate": candidate,
        "batch_size": 1,
        "chunk_size": 10,
        "action_dim": 7,
        "state_dim": 8,
        "cameras": ["agentview_image", "robot0_eye_in_hand_image"],
        "sampling_mode": sampling_mode,
        "sampling_steps": sampling_steps,
        "noise_mode": "sampled" if noise_seed is None else "request_local",
        "noise_protocol": (
            None if noise_seed is None else "pi05-request-id-sha256-boxmuller-f32-v1"
        ),
        "noise_seed": noise_seed,
    }
    if any(model.get(key) != value for key, value in expected.items()):
        raise AssertionError("Rust service metadata differs from the selected PI0.5 bundle")
    if model.get("text_geometry") != runtime["text_geometry"]:
        raise AssertionError("Rust service text geometry differs from the selected PI0.5 bundle")
    accelerators = runtime.get("accelerators", {})
    thor = "thor" in runtime
    precision = {
        "weights": "mixed_bf16_fp32" if sampling_mode == "snapflow1" else "bf16",
        "vision": (
            "tensorrt_mlp_fp8_batch2"
            if thor
            else "tensorrt_fp16_batch2"
            if "vision_trt" in accelerators
            else "torchscript_native_precision"
        ),
        "prefix_mlp": (
            "native_nvfp4"
            if thor
            else "tensorrt_fp8_e4m3_bf16_io"
            if "prefix_trt" in accelerators
            else "native_cuda_bf16"
        ),
        "expert_mlp": "native_w8a8" if thor else "native_bf16",
        "noise": "fp32",
        "euler": (
            "fp32-clamp-then-subtract" if sampling_mode == "snapflow1" else "fp32-separate-mul-add"
        ),
        "denoising_steps": sampling_steps,
    }
    if model.get("precision") != precision:
        raise AssertionError("Rust service precision differs from the selected PI0.5 bundle")


def run(
    bundle: Path,
    fixtures: Path,
    normalized_reference: Path,
    out: Path,
    port: int,
    require_parity: bool = False,
) -> dict:
    manifest = load_bundle(bundle, require_parity=require_parity)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    digest = hash_file(bundle / "manifest.json")
    base_env = dict(os.environ)
    for name in ("LD_LIBRARY_PATH", "PYTHONPATH", "DEXINF_PI05_REQUEST_NOISE_SEED"):
        base_env.pop(name, None)
    env = dict(base_env)
    env["DEXINF_PI05_TRACE"] = str(out / "fixed-trace.jsonl")
    infer_program = bundle / runtime_executable(manifest, "infer")
    env = runtime_environment(infer_program, env)
    command = [
        str(infer_program),
        "infer",
        "--bundle",
        str(bundle),
        *([] if require_parity else ["--candidate"]),
        "--request",
        str(fixtures / "request0.json"),
        "--noise-fp32",
        str(fixtures / "noise.f32"),
        "--out",
        str(out / "fixed.json"),
    ]
    with (out / "fixed.log").open("w") as log:
        subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240
        )
    fixed = json.loads((out / "fixed.json").read_text())
    trace = [json.loads(line) for line in (out / "fixed-trace.jsonl").read_text().splitlines()]
    actual = np.asarray(fixed["actions"], dtype="<f4")
    expected = np.fromfile(fixtures / "expected0.actions.f32", dtype="<f4").reshape(10, 7)
    assert actual.tobytes() == expected.tobytes()
    assert len(trace) == 1 and trace[0]["noise_sha256"] == hash_file(fixtures / "noise.f32")
    normalized = np.asarray(trace[0]["normalized_actions"], dtype="<f4")
    assert normalized.shape == (320,) and normalized.tobytes() == normalized_reference.read_bytes()

    env = dict(base_env)
    env["DEXINF_PI05_TRACE"] = str(out / "http-trace.jsonl")
    command = [
        *runtime_command(bundle, read_json(bundle / "manifest.json"), "serve"),
        "--bundle",
        str(bundle),
        *([] if require_parity else ["--candidate"]),
        "--port",
        str(port),
    ]
    endpoint = f"http://127.0.0.1:{port}"
    statuses = []
    with (out / "server.log").open("w") as log:
        process = subprocess.Popen(
            command,
            env=runtime_environment(Path(command[0]), env),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            (out / "server.pid").write_text(str(process.pid) + "\n")
            deadline = time.monotonic() + 240
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Bundled server exited before ready; see server.log")
                try:
                    health = requests.get(endpoint + "/health", timeout=2)
                    if health.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Bundled server readiness timeout")
                time.sleep(0.5)
            assert (
                Path(f"/proc/{process.pid}/exe").resolve()
                == (bundle / runtime_executable(manifest, "server")).resolve()
            )
            model_response = requests.get(endpoint + "/v1/model", timeout=10)
            model_response.raise_for_status()
            model = model_response.json()
            verify_model(model, manifest, digest, None, candidate=not require_parity)
            (out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
            maps = Path(f"/proc/{process.pid}/maps").read_text()
            assert "libpython" not in maps
            (out / "mapped-libraries.txt").write_text(
                "\n".join(
                    sorted(
                        {
                            line.split("/", 1)[1]
                            for line in maps.splitlines()
                            if "/" in line and ".so" in line
                        }
                    )
                )
                + "\n"
            )
            request = json.loads((fixtures / "request0.json").read_text())
            request["schema_version"] = 1
            request["expected_bundle_sha256"] = digest
            bad = copy.deepcopy(request)
            bad["expected_bundle_sha256"] = "0" * 64
            statuses.append(requests.post(endpoint + "/v1/infer", json=bad, timeout=15).status_code)
            bad = copy.deepcopy(request)
            bad["images"]["agentview_image"]["data"] = "invalid!"
            statuses.append(requests.post(endpoint + "/v1/infer", json=bad, timeout=15).status_code)
            bad = copy.deepcopy(request)
            bad["state"] = [0]
            statuses.append(requests.post(endpoint + "/v1/infer", json=bad, timeout=15).status_code)
            assert statuses == [409, 400, 400]
            assert requests.get(endpoint + "/ready", timeout=10).status_code == 200

            def infer(index: int) -> dict:
                payload = json.loads((fixtures / f"request{index % 6}.json").read_text())
                payload.update(
                    schema_version=1, expected_bundle_sha256=digest, request_id=f"smoke-{index}"
                )
                response = requests.post(endpoint + "/v1/infer", json=payload, timeout=60)
                response.raise_for_status()
                result = response.json()
                assert (
                    result["request_id"] == payload["request_id"]
                    and result["bundle_sha256"] == digest
                )
                actions = np.asarray(result["actions"], dtype=np.float32)
                assert actions.shape == (10, 7) and np.isfinite(actions).all()
                return result

            sequential = [infer(index) for index in range(6)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                concurrent_results = list(pool.map(infer, range(6, 10)))
            (out / "responses.json").write_text(
                json.dumps(sequential + concurrent_results, indent=2) + "\n"
            )
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)
        assert process.returncode == 0, "Normal SIGTERM should drain and exit successfully"
    traces = [json.loads(line) for line in (out / "http-trace.jsonl").read_text().splitlines()]
    assert len(traces) == 10 and len({row["noise_sha256"] for row in traces}) == 10
    assert all(row["noise_mode"] == "sampled" and row["bundle_sha256"] == digest for row in traces)
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-rust-execution-bundle-cli-http-smoke",
        "passed": True,
        "candidate_mode": not require_parity,
        "bundle_sha256": digest,
        "source_model_sha256": manifest["source"]["model_sha256"],
        "request_sha256": hash_file(fixtures / "request0.json"),
        "noise_sha256": hash_file(fixtures / "noise.f32"),
        "normalized_reference_sha256": hash_file(normalized_reference),
        "normalized_320_bitwise_equal": True,
        "final_70_bitwise_equal": True,
        "invalid_request_statuses": statuses,
        "successful_http_requests": 10,
        "concurrent_requests": 4,
        "unique_sampled_noise": 10,
        "sigterm_exit": process.returncode,
        "no_python_in_server_maps": True,
        "script_sha256": hash_file(Path(__file__)),
        "evidence_sha256": {p.name: hash_file(p) for p in out.iterdir() if p.is_file()},
        "quality_claim": False,
        "formal_latency_claim": False,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["bundle", "fixtures", "normalized-reference", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, default=18095)
    parser.add_argument(
        "--require-parity",
        action="store_true",
        help="Check ordinary CLI/server startup without --candidate",
    )
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))

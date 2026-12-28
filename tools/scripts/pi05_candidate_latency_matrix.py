"""Measure PI0.5 candidate model, preencoded HTTP, and SDK client latency.

Run the direct and transport phases as separate processes so their CUDA
contexts do not compete for memory on a 24 GiB evaluation GPU.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from dexinf.artifacts import canonical_digest
from dexinf.client import Client
from tools.scripts.pi05_candidate_dead_output_action_parity import _request
from dexinf.artifacts import hash_file as sha256


def statistics(values: list[float]) -> dict:
    if not values or not np.isfinite(values).all():
        raise ValueError("PI0.5 latency samples missing or nonfinite")
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p99_ms": float(np.percentile(values, 99)),
        "samples_ms": values,
    }


def direct(
    bundle: Path,
    observation: Path,
    out: Path,
    *,
    device: str,
    warmups: int,
    samples: int,
    native: Path | None = None,
    expert_execution: str = "host",
) -> dict:
    from tools.scripts.pi05_candidate_native_server import Pi05CandidateNative

    backend = Pi05CandidateNative(
        bundle / "model",
        bundle / "vision/pi05-vision.ts",
        bundle / "vision/report.json",
        native or bundle / "native",
        device=device,
        prefix_execution="device_kv",
        expert_execution=expert_execution,
    )
    try:
        request = _request(observation)
        for _ in range(warmups):
            backend.infer(request)
        wall, policy = [], []
        for _ in range(samples):
            start = time.perf_counter()
            response = backend.infer(request)
            wall.append((time.perf_counter() - start) * 1000)
            policy.append(float(response["timings"]["policy_wall_ms"]))
            if response["shape"] != [10, 7] or response["bundle_sha256"] != backend.identity:
                raise AssertionError("PI0.5 direct response contract differs")
        result = {
            "phase": "direct",
            "runtime_bundle_sha256": backend.identity,
            "prefix_execution": backend.capabilities["prefix_execution"],
            "expert_execution": backend.capabilities["expert_execution"],
            "runtime_source_map_sha256": canonical_digest(backend.capabilities["source_sha256"]),
            "policy_wall": statistics(policy),
            "caller_wall": statistics(wall),
        }
    finally:
        backend.close()
    return result


def transport(
    bundle: Path,
    observation: Path,
    out: Path,
    *,
    device: str,
    host: str,
    port: int,
    warmups: int,
    samples: int,
    native: Path | None = None,
    expert_execution: str = "host",
) -> dict:
    import requests

    with np.load(observation, allow_pickle=False) as archive:
        instruction = str(archive["prompt"])
        images = {
            "agentview_image": archive["base_image"].copy(),
            "robot0_eye_in_hand_image": archive["wrist_image"].copy(),
        }
        state = archive["state"].copy()
    url = f"http://{host}:{port}"
    command = [
        sys.executable,
        "-m",
        "tools.scripts.pi05_candidate_native_server",
        "--candidate",
        str(bundle / "model"),
        "--vision-artifact",
        str(bundle / "vision/pi05-vision.ts"),
        "--vision-report",
        str(bundle / "vision/report.json"),
        "--native-dir",
        str(native if native is not None else bundle / "native"),
    ]
    command += [
        "--device",
        device,
        "--prefix-execution",
        "device_kv",
        "--expert-execution",
        expert_execution,
        "--host",
        host,
        "--port",
        str(port),
    ]
    server_log = out.with_suffix(".server.log")
    server_log.parent.mkdir(parents=True, exist_ok=True)
    with server_log.open("w") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 300
            session = requests.Session()
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"PI0.5 latency server exited: {process.returncode}")
                try:
                    health = session.get(f"{url}/health", timeout=2)
                    if health.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("PI0.5 latency server readiness timed out")
            with Client(url, timeout=120) as client:
                model = client.model()
                if (
                    model.get("prefix_execution") != "device_kv"
                    or model.get("expert_execution") != expert_execution
                    or model.get("model_id") != "pi05-libero"
                ):
                    raise AssertionError("PI0.5 latency server selected wrong runtime")
                request = _request(observation)
                request["expected_bundle_sha256"] = model["bundle_sha256"]

                def server_call():
                    started = time.perf_counter()
                    response = session.post(f"{url}/v1/infer", json=request, timeout=120)
                    elapsed = (time.perf_counter() - started) * 1000
                    response.raise_for_status()
                    value = response.json()
                    if value.get("bundle_sha256") != model["bundle_sha256"] or value.get(
                        "shape"
                    ) != [10, 7]:
                        raise AssertionError("PI0.5 HTTP response contract differs")
                    return elapsed, float(value["timings"]["policy_wall_ms"])

                def client_call():
                    started = time.perf_counter()
                    value = client.infer(instruction=instruction, images=images, state=state)
                    elapsed = (time.perf_counter() - started) * 1000
                    return elapsed, float(value.timings["policy_wall_ms"])

                for _ in range(warmups):
                    server_call()
                    client_call()
                server_wall, server_policy = [], []
                client_wall, client_policy = [], []
                for _ in range(samples):
                    a, b = server_call()
                    server_wall.append(a)
                    server_policy.append(b)
                    a, b = client_call()
                    client_wall.append(a)
                    client_policy.append(b)
                return {
                    "phase": "transport",
                    "runtime_bundle_sha256": model["bundle_sha256"],
                    "prefix_execution": model["prefix_execution"],
                    "expert_execution": model["expert_execution"],
                    "runtime_source_map_sha256": canonical_digest(model["source_sha256"]),
                    "preencoded_http_wall": statistics(server_wall),
                    "preencoded_server_policy_wall": statistics(server_policy),
                    "sdk_client_wall": statistics(client_wall),
                    "sdk_server_policy_wall": statistics(client_policy),
                }
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def run(
    phase: str,
    bundle: Path,
    observation: Path,
    out: Path,
    *,
    device: str,
    host: str,
    port: int,
    warmups: int,
    samples: int,
    native: Path | None = None,
    expert_execution: str = "host",
) -> dict:
    if warmups < 1 or samples < 20:
        raise ValueError("PI0.5 latency requires warmups and at least 20 samples")
    if expert_execution not in ("host", "device", "graph", "full_graph"):
        raise ValueError("PI0.5 latency expert mode differs")
    if phase == "direct":
        result = direct(
            bundle,
            observation,
            out,
            device=device,
            warmups=warmups,
            samples=samples,
            native=native,
            expert_execution=expert_execution,
        )
    elif phase == "transport":
        result = transport(
            bundle,
            observation,
            out,
            device=device,
            host=host,
            port=port,
            warmups=warmups,
            samples=samples,
            native=native,
            expert_execution=expert_execution,
        )
    else:
        raise ValueError("Unknown PI0.5 latency phase")
    result.update(
        {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-candidate-expert-mode-latency-matched-gpu",
            "bundle_manifest_sha256": sha256(bundle / "manifest.json"),
            "observation_sha256": sha256(observation),
            "script_sha256": sha256(Path(__file__).resolve()),
            "device": device,
            "host": host,
            "port": port,
            "warmups": warmups,
            "samples": samples,
            "noise_mode": "sampled",
            "concurrency": 1,
            "expert_execution": expert_execution,
            "native_build_manifest_sha256": (
                sha256((native or bundle / "native") / "build-manifest.json")
                if ((native or bundle / "native") / "build-manifest.json").is_file()
                else None
            ),
            "closed_loop_quality_claim": False,
        }
    )
    if phase == "transport":
        result["server_log_sha256"] = sha256(out.with_suffix(".server.log"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("direct", "transport"), required=True)
    for name in ("bundle", "observation", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18075)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument(
        "--native", type=Path, help="Use a source-bound native cohort outside the bundle"
    )
    parser.add_argument(
        "--expert-execution", default="host", choices=("host", "device", "graph", "full_graph")
    )
    args = parser.parse_args()
    result = run(
        args.phase,
        args.bundle,
        args.observation,
        args.out,
        device=args.device,
        host=args.host,
        port=args.port,
        warmups=args.warmups,
        samples=args.samples,
        native=args.native,
        expert_execution=args.expert_execution,
    )
    print(
        json.dumps(
            {
                key: value["p50_ms"]
                for key, value in result.items()
                if isinstance(value, dict) and "p50_ms" in value
            },
            indent=2,
        )
    )

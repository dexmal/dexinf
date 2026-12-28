"""Measure PI0.5 cold startup and bounded HTTP concurrency.

This diagnostic lives outside the candidate runtime source map. Run its two
phases as separate processes so the direct CUDA context is released before
the HTTP server starts. It does not replace the matched quality/latency gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from tools.scripts.pi05_candidate_dead_output_action_parity import _request


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric(values: list[float]) -> dict:
    if not values or not np.isfinite(values).all():
        raise ValueError("PI0.5 operational samples missing or nonfinite")
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p99_ms": float(np.percentile(values, 99)),
        "samples_ms": values,
    }


def gpu_memory(physical_gpu: int) -> int:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(physical_gpu),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(output.strip().splitlines()[0].strip())


def direct_startup(args: argparse.Namespace) -> dict:
    import torch
    from tools.scripts import pi05_candidate_native_server as server

    capture = {}
    original_graph = server.Pi05FullStepGraph

    def timed_graph(*graph_args, **graph_kwargs):
        started = time.perf_counter()
        graph = original_graph(*graph_args, **graph_kwargs)
        torch.cuda.synchronize(args.device)
        capture["full_graph_constructor_ms"] = (time.perf_counter() - started) * 1000
        return graph

    server.Pi05FullStepGraph = timed_graph
    initial_gpu_mib = gpu_memory(args.physical_gpu)
    started = time.perf_counter()
    backend = server.Pi05CandidateNative(
        args.bundle / "model",
        args.bundle / "vision/pi05-vision.ts",
        args.bundle / "vision/report.json",
        args.bundle / "native",
        device=args.device,
        prefix_execution="device_kv",
        expert_execution="full_graph",
    )
    try:
        torch.cuda.synchronize(args.device)
        constructor_ms = (time.perf_counter() - started) * 1000
        loaded_gpu_mib = gpu_memory(args.physical_gpu)
        started = time.perf_counter()
        response = backend.infer(_request(args.observation))
        first_request_ms = (time.perf_counter() - started) * 1000
        if response["shape"] != [10, 7] or response["bundle_sha256"] != backend.identity:
            raise AssertionError("PI0.5 operational direct identity differs")
        return {
            "phase": "direct_startup",
            "runtime_bundle_sha256": backend.identity,
            "runtime_source_sha256": backend.capabilities["source_sha256"],
            "constructor_ms": constructor_ms,
            **capture,
            "first_request_wall_ms": first_request_ms,
            "first_request_policy_ms": response["timings"]["policy_wall_ms"],
            "gpu_memory_before_mib": initial_gpu_mib,
            "gpu_memory_loaded_mib": loaded_gpu_mib,
            "gpu_memory_first_request_mib": gpu_memory(args.physical_gpu),
            "torch_max_allocated_mib": torch.cuda.max_memory_allocated(args.device) / 2**20,
            "torch_max_reserved_mib": torch.cuda.max_memory_reserved(args.device) / 2**20,
        }
    finally:
        backend.close()


def transport_concurrency(args: argparse.Namespace) -> dict:
    import psutil
    import requests

    # Fail before loading the model if an existing service owns this port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", args.port))
    before_gpu_mib = gpu_memory(args.physical_gpu)
    url = f"http://127.0.0.1:{args.port}"
    command = [
        sys.executable,
        "-m",
        "tools.scripts.pi05_candidate_native_server",
        "--candidate",
        str(args.bundle / "model"),
        "--vision-artifact",
        str(args.bundle / "vision/pi05-vision.ts"),
        "--vision-report",
        str(args.bundle / "vision/report.json"),
        "--native-dir",
        str(args.bundle / "native"),
        "--device",
        args.device,
        "--prefix-execution",
        "device_kv",
        "--expert-execution",
        "full_graph",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    log = args.out.with_suffix(".server.log")
    with log.open("w") as stream:
        started = time.perf_counter()
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"PI0.5 operational server exited: {process.returncode}")
                try:
                    if requests.get(f"{url}/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("PI0.5 operational server readiness timed out")
            listener = psutil.Process(process.pid)
            if not any(
                connection.status == psutil.CONN_LISTEN and connection.laddr.port == args.port
                for connection in listener.net_connections(kind="tcp")
            ):
                raise RuntimeError("PI0.5 health endpoint is not owned by the spawned server")
            startup_ms = (time.perf_counter() - started) * 1000
            ready_gpu_mib = gpu_memory(args.physical_gpu)
            model = requests.get(f"{url}/v1/model", timeout=10).json()
            if (
                model.get("model_id") != "pi05-libero"
                or model.get("prefix_execution") != "device_kv"
                or model.get("expert_execution") != "full_graph"
            ):
                raise AssertionError("PI0.5 operational server mode differs")
            request = _request(args.observation)
            request["expected_bundle_sha256"] = model["bundle_sha256"]
            local = threading.local()

            def call(_index: int) -> tuple[float, float]:
                if not hasattr(local, "session"):
                    local.session = requests.Session()
                begun = time.perf_counter()
                response = local.session.post(f"{url}/v1/infer", json=request, timeout=120)
                elapsed = (time.perf_counter() - begun) * 1000
                response.raise_for_status()
                data = response.json()
                if data.get("bundle_sha256") != model["bundle_sha256"] or data.get("shape") != [
                    10,
                    7,
                ]:
                    raise AssertionError("PI0.5 operational response identity differs")
                return elapsed, float(data["timings"]["policy_wall_ms"])

            rows = {}
            for concurrency in args.concurrency:
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    list(pool.map(call, range(args.warmups)))
                    begun = time.perf_counter()
                    samples = list(pool.map(call, range(args.samples)))
                    elapsed_s = time.perf_counter() - begun
                rows[str(concurrency)] = {
                    "request_wall": metric([item[0] for item in samples]),
                    "server_policy_wall": metric([item[1] for item in samples]),
                    "total_wall_s": elapsed_s,
                    "throughput_requests_per_s": args.samples / elapsed_s,
                    "gpu_memory_after_mib": gpu_memory(args.physical_gpu),
                }
            return {
                "phase": "transport_concurrency",
                "runtime_bundle_sha256": model["bundle_sha256"],
                "runtime_source_sha256": model["source_sha256"],
                "startup_to_health_ms": startup_ms,
                "gpu_memory_before_mib": before_gpu_mib,
                "gpu_memory_ready_mib": ready_gpu_mib,
                "warmups_per_concurrency": args.warmups,
                "samples_per_concurrency": args.samples,
                "concurrency": rows,
            }
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", choices=("direct_startup", "transport_concurrency"), required=True
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    if args.warmups < 1 or args.samples < 20 or any(value < 1 for value in args.concurrency):
        parser.error("PI0.5 operational benchmark needs warmups and >=20 samples")
    if args.out.exists():
        raise FileExistsError(args.out)
    result = direct_startup(args) if args.phase == "direct_startup" else transport_concurrency(args)
    result.update(
        {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-operational-startup-memory-and-http-concurrency",
            "bundle_manifest_sha256": sha256(args.bundle / "manifest.json"),
            "observation_sha256": sha256(args.observation),
            "script_sha256": sha256(Path(__file__).resolve()),
            "physical_gpu": args.physical_gpu,
            "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "notes": "Graph constructor timing measures object/buffer initialization, not CUDA Graph capture. Capture occurs during the first policy request and is not isolated by this probe. Startup-to-health includes model loading but excludes first-request capture. nvidia-smi memory is sampled, not peak; torch allocator peaks exclude native allocations. HTTP concurrency is bounded by the candidate's policy lock.",
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

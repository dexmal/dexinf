#!/usr/bin/env python3
"""Sequential HTTP checks and latency for the exact bundle validated by the fixtures.

Includes JSON/transport/decode/preprocess/model/postprocess, excluding image
encoding, service startup and warmup. HTTP noise is sampled by each service;
fixed-noise numerical equality is checked separately by validate_dm05_thor.py.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dexinf.artifacts import file_record, hash_file
from tools.scripts.native.validate_dm05_thor import (
    bundle_context,
    read_fixtures,
    report_identity,
    write_report,
)


def checked_reports(args, context):
    output = args.parity.parent
    fixtures = read_fixtures(output, context)
    identity = report_identity(output, context)
    parity = json.loads(args.parity.read_text())
    full = json.loads(args.full_request_parity.read_text())
    for report in (parity, full):
        if report.get("status") != "passed" or any(report.get(k) != v for k, v in identity.items()):
            raise ValueError("passed reports for this bundle and fixture set are required")
    if fixtures["cases"] != [0, 1, 2]:
        raise ValueError("HTTP measurement requires all three fixed-input cases")
    repeats = parity.get("repeats")
    if type(repeats) is not int or repeats < 2:
        raise ValueError("fixed-input parity must include ascending and descending passes")
    expected = [
        f"b{bucket}-case{case}.npz"
        for repeat in range(repeats)
        for bucket in (identity["buckets"] if repeat % 2 == 0 else identity["buckets"][::-1])
        for case in fixtures["cases"]
    ]
    rows = parity.get("cases", [])
    if [row.get("case") for row in rows] != expected or not all(
        row.get("exact") is True
        and row.get("finite") is True
        and row.get("suffix_iterations") == identity["diffusion_steps"]
        and row.get("suffix_layer_executions") == 34 * identity["diffusion_steps"]
        and row.get("fixture_sha256") == fixtures["files"][row["case"]]["sha256"]
        and row.get("prefix_bucket") == row.get("expected_bucket")
        and row.get("prefix_bucket") == int(row["case"].split("-")[0][1:])
        for row in rows
    ):
        raise ValueError("incomplete or failed fixed-input parity coverage")
    if (
        full.get("exact") is not True
        or full.get("shape") != [identity["chunk_size"], identity["action_dim"]]
        or full.get("noise_sha256") != fixtures["files"]["noise.bf16"]["sha256"]
        or full.get("request_sha256") != fixtures["files"]["request.json"]["sha256"]
        or full.get("reference_sha256") != fixtures["files"]["full-request-reference.npz"]["sha256"]
    ):
        raise ValueError("full-request parity differs from the current fixtures")
    return fixtures, identity


def make_request(args, context, fixtures):
    request = json.loads((args.parity.parent / "request.json").read_text())
    cameras = context["identity"]["cameras"]
    paths = args.images or [Path(request["images"][name]["path"]) for name in cameras]
    if [file_record(path) for path in paths] != fixtures["reference"]["images"]:
        raise ValueError("HTTP images differ from the fixed-input fixture images/order")
    images = [base64.b64encode(path.read_bytes()).decode() for path in paths]
    if args.implementation == "native":
        request["images"] = {
            name: {"encoding": "png", "data": image} for name, image in zip(cameras, images)
        }
        return request
    return {
        "observation": {
            "prompt": request["instruction"],
            "state": request["state"],
            "images": {str(i + 1): value for i, value in enumerate(images)},
        }
    }


def summary(values):
    return {
        "mean_ms": float(np.mean(values)),
        **{f"p{q}_ms": float(np.percentile(values, q)) for q in (50, 90, 99)},
    }


def benchmark(args, context):
    fixtures, identity = checked_reports(args, context)
    request = make_request(args, context, fixtures)
    native = args.implementation == "native"
    url = args.url.rstrip("/")
    results, timings = [], []
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(url + ("/ready" if native else "/health"), timeout=30)
        response.raise_for_status()
        if response.json().get("status") != "ready":
            raise ValueError("HTTP service is not ready")
        response = session.get(url + "/v1/model", timeout=30)
        response.raise_for_status()
        capabilities = response.json()
        expected = {
            key: identity[key]
            for key in (
                "bundle_sha256",
                "model_id",
                "cameras",
                "chunk_size",
                "action_dim",
                "state_dim",
            )
        }
        expected["execution_mode"] = "thorFP8" if native else "reference-fast"
        if not native:
            expected["fixtures_sha256"] = identity["fixtures_sha256"]
        if any(capabilities.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "HTTP service identity/configuration differs from the validated bundle"
            )
        for index in range(args.warmup + args.samples):
            start = time.perf_counter_ns()
            response = session.post(url + "/v1/infer", json=request, timeout=60)
            response.raise_for_status()
            payload = response.json()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            actions = np.asarray(payload["actions"], dtype=np.float32)
            if (
                actions.shape != (identity["chunk_size"], identity["action_dim"])
                or not np.isfinite(actions).all()
            ):
                raise ValueError("invalid HTTP action shape or nonfinite actions")
            if native and (
                payload.get("bundle_sha256") != identity["bundle_sha256"]
                or payload.get("execution_mode") != "thorFP8"
            ):
                raise ValueError("HTTP response identity changed during measurement")
            if index >= args.warmup:
                results.append(elapsed)
                timings.append(payload.get("timings", payload.get("metadata", {})))
    numeric_keys = set.intersection(
        *[
            {
                key
                for key, value in row.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and np.isfinite(value)
            }
            for row in timings
        ]
    )
    report = {
        **identity,
        "status": "passed",
        "implementation": args.implementation,
        "url": args.url,
        "samples": args.samples,
        "warmup": args.warmup,
        "concurrency": 1,
        "scope": "HTTP JSON/transport/decode/preprocess/model/postprocess; excludes image encoding/startup/warmup",
        "parity_sha256": hash_file(args.parity),
        "full_request_parity_sha256": hash_file(args.full_request_parity),
        "capabilities": capabilities,
        "request_sha256": hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
        "images": fixtures["reference"]["images"],
        "http": summary(results),
        "samples_ms": results,
        "server_timings": timings,
        "timings": {key: summary([row[key] for row in timings]) for key in sorted(numeric_keys)},
    }
    write_report(args.output, report)
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("samples_ms", "server_timings")
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--implementation", choices=("native", "reference"), required=True)
    parser.add_argument(
        "--images", type=Path, nargs="+", help="must match the fixture images/order"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--full-request-parity", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 1:
        parser.error("positive samples and warmup are required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.output, {"status": "failed", "reason": "run incomplete"})
    try:
        benchmark(args, bundle_context(args.bundle))
    except Exception as error:
        write_report(args.output, {"status": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()

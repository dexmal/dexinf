"""Measure DM05 LIBERO HTTP latency with one new connection per request."""

import argparse
import base64
import http.client
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    endpoint = args.url.rstrip("/")
    assets = Path(__file__).resolve().parent / "assets"
    state = json.loads((assets / "state.json").read_text())
    files = {"agentview_image": "agentview.jpg", "robot0_eye_in_hand_image": "wrist.jpg"}

    # Model discovery, image file reads and base64 encoding are outside the timer.
    contract_response = requests.get(f"{endpoint}/v1/model", timeout=60)
    contract_response.raise_for_status()
    contract = contract_response.json()
    if contract.get("model_id") != "dm05-libero":
        raise ValueError("This benchmark uses DM05 LIBERO observations")

    images = {
        name: {
            "encoding": "jpeg",
            "data": base64.b64encode((assets / files[name]).read_bytes()).decode("ascii"),
        }
        for name in contract["cameras"]
    }
    request_template = {
        "schema_version": 1,
        "instruction": "pick up the object",
        "expected_bundle_sha256": contract["bundle_sha256"],
        "images": images,
        "state": state,
    }

    origin = urlsplit(endpoint)
    connection_type = (
        http.client.HTTPSConnection if origin.scheme == "https" else http.client.HTTPConnection
    )
    port = origin.port or (443 if origin.scheme == "https" else 80)
    infer_path = origin.path.rstrip("/") + "/v1/infer"

    wall_ms = []
    reported = {}
    for index in range(args.samples):
        request_id = f"http-bench-{index}"
        payload = dict(request_template)
        payload["request_id"] = request_id

        started = time.perf_counter_ns()
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        connection = connection_type(origin.hostname, port, timeout=60)
        try:
            connection.request(
                "POST",
                infer_path,
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                },
            )
            response = connection.getresponse()
            raw = response.read()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {raw[:512].decode(errors='replace')}")
            result = json.loads(raw)
        finally:
            connection.close()
        elapsed = (time.perf_counter_ns() - started) / 1e6

        if (
            result.get("schema_version") != 1
            or result.get("model_id") != contract["model_id"]
            or result.get("bundle_sha256") != contract["bundle_sha256"]
            or result.get("request_id") != request_id
        ):
            raise ValueError("Inference response does not match this request, protocol or bundle")
        actions = np.asarray(result.get("actions"))
        if (
            result.get("shape") != [10, 7]
            or actions.shape != (10, 7)
            or actions.dtype.kind not in "fiu"
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Expected a finite 10 × 7 DM05 LIBERO action chunk")
        wall_ms.append(elapsed)
        for key, value in result.get("timings", {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                reported.setdefault(key, []).append(float(value))

    print(
        {
            "measurement": "HTTP wall time; pre-encoded images; a new TCP connection per request",
            "bundle": contract["bundle_sha256"],
            "samples": len(wall_ms),
            "p50_ms": float(np.percentile(wall_ms, 50)),
            "p99_ms": float(np.percentile(wall_ms, 99)),
        }
    )
    for key, values in reported.items():
        print(
            {
                "server_timing": key,
                "p50": float(np.percentile(values, 50)),
                "p99": float(np.percentile(values, 99)),
            }
        )


if __name__ == "__main__":
    main()

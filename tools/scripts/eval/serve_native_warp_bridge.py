#!/usr/bin/env python3
"""Forward Warp multipart requests unchanged to the pinned native RoboTwin2 servers."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, request

EXPECTED_BUNDLE = "2c7b19421f35b31a450c48684dee44b338ad45eea5e7377b5616c23551b1f61f"
EXPECTED_WEIGHTS = "d7cfe7655a749253b7a02d00be000b3dd6dad434a231bc8707deacc64682aa4c"
CAMERAS = ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"]


def make_app(native_urls: str, model_path: str):
    manifest = json.loads((Path(model_path) / "manifest.json").read_text())
    if manifest["files"]["model.safetensors"]["sha256"] != EXPECTED_WEIGHTS:
        raise ValueError("Expected the pinned RoboTwin2 checkpoint")
    urls = [url.strip().rstrip("/") for url in native_urls.split(",")]
    if not urls or any(not url.startswith("http://") for url in urls):
        raise ValueError("Expected private native HTTP endpoints")
    startup_session = requests.Session()
    for url in urls:
        model = startup_session.get(url + "/v1/model", timeout=10).json()
        if (
            model.get("bundle_sha256") != EXPECTED_BUNDLE
            or model.get("model_id") != "dm05-robotwin2"
            or model.get("cameras") != CAMERAS
            or model.get("state_dim") != 14
            or model.get("action_dim") != 14
            or model.get("chunk_size") != 50
        ):
            raise ValueError("Native server has a different RoboTwin2 bundle or model contract")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
    select_lock = threading.Lock()
    thread_state = threading.local()
    next_url = 0

    def client():
        """Reuse native connections without sharing a Session across Flask threads."""
        if not hasattr(thread_state, "session"):
            thread_state.session = requests.Session()
        return thread_state.session

    @app.get("/health")
    @app.get("/healthz")
    def health():
        states = [client().get(url + "/health", timeout=5).json() for url in urls]
        return jsonify(
            {
                "ready": all(
                    value.get("status") == "ready" and value.get("bundle_sha256") == EXPECTED_BUNDLE
                    for value in states
                ),
                "backend": "raw_transport_to_dexinf_rust",
                "model_id": "dm05-robotwin2",
                "bundle_sha256": EXPECTED_BUNDLE,
                "native_workers": len(urls),
                "diffusion_steps": 1,
                "chunk_size": 50,
                "action_dim": 14,
                "model_batch_size": 1,
            }
        )

    @app.get("/v1/model")
    def model():
        upstream = client().get(urls[0] + "/v1/model", timeout=5)
        return Response(
            upstream.content,
            status=upstream.status_code,
            content_type=upstream.headers.get("Content-Type", "application/json"),
        )

    @app.post("/process_frame")
    def process_frame():
        nonlocal next_url
        content_type = request.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/form-data;"):
            return jsonify({"error": "Expected multipart/form-data"}), 400
        body = request.get_data()
        with select_lock:
            url = urls[next_url % len(urls)]
            next_url += 1
        try:
            upstream = client().post(
                url + "/process_frame",
                data=body,
                headers={"Content-Type": content_type},
                timeout=60,
            )
        except requests.RequestException as error:
            return jsonify({"error": str(error)}), 502
        return Response(
            upstream.content,
            status=upstream.status_code,
            content_type=upstream.headers.get("Content-Type", "application/json"),
        )

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", "--model", required=True)
    parser.add_argument("--port", type=int, default=7891)
    parser.add_argument("--native-urls", required=True)
    args, _ = parser.parse_known_args()
    make_app(args.native_urls, args.model_name_or_path).run(
        host="0.0.0.0", port=args.port, threaded=True
    )


if __name__ == "__main__":
    main()

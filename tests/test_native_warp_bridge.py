"""The Pro6K adapter must preserve the public Warp wire format for Rust."""

import json

import requests
from urllib3.filepost import encode_multipart_formdata

from tools.scripts.eval.serve_native_warp_bridge import (
    EXPECTED_BUNDLE,
    EXPECTED_WEIGHTS,
    make_app,
)


class _Reply:
    def __init__(self, value=None, *, content=None, status_code=200):
        self.value = value
        self.content = content if content is not None else json.dumps(value).encode()
        self.status_code = status_code
        self.headers = {"Content-Type": "application/json"}

    def json(self):
        return self.value


def test_bridge_preserves_batched_public_multipart_and_native_response(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": {"model.safetensors": {"sha256": EXPECTED_WEIGHTS}}})
    )
    model = {
        "bundle_sha256": EXPECTED_BUNDLE,
        "model_id": "dm05-robotwin2",
        "cameras": ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"],
        "state_dim": 14,
        "action_dim": 14,
        "chunk_size": 50,
    }
    health = {"status": "ready", "bundle_sha256": EXPECTED_BUNDLE}
    seen = []
    health_clients = []

    def get(_session, url, timeout):
        assert timeout in (5, 10)
        if url.endswith("/health"):
            health_clients.append(_session)
        return _Reply(model if url.endswith("/v1/model") else health)

    def post(_session, url, data, headers, timeout):
        seen.append((_session, url, data, headers["Content-Type"], timeout))
        return _Reply(content=b'{"response":[[0.0]],"transport_batch_size":2}')

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(requests.Session, "post", post)
    app = make_app("http://native.invalid:18991", str(tmp_path))
    health_response = app.test_client().get("/health").json
    assert health_response["ready"] is True
    assert (
        health_response["diffusion_steps"],
        health_response["chunk_size"],
        health_response["action_dim"],
        health_response["model_batch_size"],
    ) == (1, 50, 14, 1)
    fields = [("batch_size", "2")]
    for i in range(2):
        fields.extend([("text", f"task-{i}"), ("states", json.dumps([0.0] * 14))])
        fields.extend(
            ("image", (f"camera-{camera}.png", bytes([i, camera, 0, 255]))) for camera in range(3)
        )
    body, content_type = encode_multipart_formdata(fields)
    response = app.test_client().post("/process_frame", data=body, content_type=content_type)
    assert response.status_code == 200
    assert response.data == b'{"response":[[0.0]],"transport_batch_size":2}'
    assert len(health_clients) == 1
    assert seen == [
        (health_clients[0], "http://native.invalid:18991/process_frame", body, content_type, 60)
    ]
    invalid = app.test_client().post(
        "/process_frame", data=b"bad", content_type="application/octet-stream"
    )
    assert invalid.status_code == 400
    assert len(seen) == 1

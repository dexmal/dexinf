"""The paired PI0.5 trace compares observations across different runtimes."""

import json

import numpy as np

from tools.scripts.pi05_diagnostic_trace import record_call


def test_input_hash_excludes_runtime_identity(monkeypatch, tmp_path):
    trace = tmp_path / "calls.jsonl"
    monkeypatch.setenv("PI05_DIAGNOSTIC_TRACE", str(trace))
    observation = {
        "schema_version": 1,
        "instruction": "pick up the bowl",
        "images": {
            "agentview_image": {"encoding": "png", "data": "abc"},
            "robot0_eye_in_hand_image": {"encoding": "png", "data": "def"},
        },
        "state": [0.0] * 8,
    }
    actions = np.zeros((10, 7), dtype=np.float32)
    noise = np.zeros((10, 32), dtype=np.float32)
    record_call({**observation, "expected_bundle_sha256": "control"}, actions, noise, "control")
    record_call({**observation, "expected_bundle_sha256": "native"}, actions, noise, "native")
    first, second = [json.loads(line) for line in trace.read_text().splitlines()]
    assert first["input_sha256"] == second["input_sha256"]
    assert first["request_sha256"] != second["request_sha256"]
    assert first["noise_sha256"] == second["noise_sha256"]
    assert first["gripper_signs"] == [0] * 10

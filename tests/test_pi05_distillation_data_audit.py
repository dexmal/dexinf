from types import SimpleNamespace
import json

import numpy as np

from tools.scripts.pi05_distillation_data_audit import (
    ACTION_DIM,
    expected_action_sequence,
    quantile_then_pad,
    sha256,
    verify_dataset_manifest,
)


def test_future_actions_clamp_and_mark_padding():
    class Raw:
        hf_dataset = [{"actions": np.full(7, index, dtype=np.float32)} for index in range(6)]

    actions, padding = expected_action_sequence(Raw(), 4, 6)
    np.testing.assert_array_equal(actions[:, 0], [4, 5, 5, 5, 5, 5, 5, 5, 5, 5])
    np.testing.assert_array_equal(
        padding, [False, False, True, True, True, True, True, True, True, True]
    )


def test_quantile_normalization_precedes_zero_padding():
    raw = np.asarray([[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]], dtype=np.float32)
    stats = SimpleNamespace(
        q01=np.zeros(7, dtype=np.float32), q99=np.full(7, 12.0, dtype=np.float32)
    )
    result = quantile_then_pad(raw, stats)
    assert result.shape == (1, ACTION_DIM)
    np.testing.assert_array_equal(result[:, 7:], 0.0)
    expected = ((raw / np.float32(12.0 + 1e-6)) * 2.0 - 1.0).astype(np.float32)
    np.testing.assert_array_equal(result[:, :7], expected)


def test_manifest_verification_rehashes_objects(tmp_path):
    payload = tmp_path / "meta" / "info.json"
    payload.parent.mkdir()
    payload.write_text(json.dumps({"fps": 10}))
    manifest = {
        "files": [
            {
                "path": "meta/info.json",
                "size_bytes": payload.stat().st_size,
                "sha256": sha256(payload),
            }
        ]
    }
    result = verify_dataset_manifest(tmp_path.resolve(), manifest)
    assert result["objects_verified"] == 1
    assert result["bytes_verified"] == payload.stat().st_size

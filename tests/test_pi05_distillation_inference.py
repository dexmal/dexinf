import json

import numpy as np
import pytest

from dexinf.models.pi05.distillation_inference import (
    _StudentSampler,
    checkpoint_contract,
    distillation_identity,
    paired_noise,
    paired_noise_key,
    sha256,
    validate_paired_noise_hash,
)


def checkpoint(tmp_path, *, student=False):
    (tmp_path / "model.safetensors").write_bytes(b"immutable-weights")
    (tmp_path / "config.json").write_text('{"precision":"bfloat16"}')
    norm = tmp_path / "assets/physical-intelligence/libero/norm_stats.json"
    norm.parent.mkdir(parents=True)
    norm.write_text('{"norm":"fixture"}')
    if student:
        (tmp_path / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "family": "pi05",
                    "kind": "snapflow_student",
                    "sampling": "snapflow1",
                    "weights_sha256": sha256(tmp_path / "model.safetensors"),
                }
            )
        )
    return tmp_path


def test_noise_key_is_deterministic_and_arm_independent():
    request = "paired/libero_goal/task03/episode17/replan009"
    key = paired_noise_key(request, 7)
    assert key.hex() == "19e5ef5ca20b3ec4227887a8c7206e959a31b6db35256de952a0b66d9bfafcb2"
    first, first_hash = paired_noise(request, 7)
    second, second_hash = paired_noise(request, 7)
    np.testing.assert_array_equal(first, second)
    assert first_hash == second_hash
    assert first.shape == (10, 32) and first.dtype == np.float32
    assert not np.array_equal(first, paired_noise(request + "x", 7)[0])


def test_request_local_noise_evidence_is_required_and_exact():
    expected = "a" * 64
    assert validate_paired_noise_hash(expected, expected) == expected
    with pytest.raises(ValueError, match="lacks a valid"):
        validate_paired_noise_hash(None, expected)
    with pytest.raises(ValueError, match="different paired noise"):
        validate_paired_noise_hash("b" * 64, expected)


def test_arm_identity_changes_without_changing_paired_noise(tmp_path):
    contract = checkpoint_contract(checkpoint(tmp_path), "original_t10")
    t10 = distillation_identity(contract, "original_t10", 7)
    n1 = distillation_identity(contract, "original_n1", 7)
    assert t10 != n1
    np.testing.assert_array_equal(
        paired_noise("same-request", 7)[0], paired_noise("same-request", 7)[0]
    )
    with pytest.raises(TypeError):
        # The identity is a string value; callers cannot mutate provenance in place.
        t10[0] = "0"


def test_checkpoint_identity_binds_transform_assets(tmp_path):
    checkpoint(tmp_path)
    first = checkpoint_contract(tmp_path, "original_t10")
    norm = tmp_path / "assets/physical-intelligence/libero/norm_stats.json"
    norm.write_text('{"norm":"changed"}')
    second = checkpoint_contract(tmp_path, "original_t10")
    assert first["norm_stats_sha256"] != second["norm_stats_sha256"]
    assert distillation_identity(first, "original_t10", 7) != distillation_identity(
        second, "original_t10", 7
    )


def test_student_requires_manifest_hash_and_trained_target(tmp_path):
    checkpoint(tmp_path, student=True)
    contract = checkpoint_contract(tmp_path, "snapflow_student")
    assert contract["weights_sha256"] == sha256(tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="undistilled"):
        checkpoint_contract(tmp_path, "original_t10")

    class Adapter:
        def assert_target_time(self, *, trained):
            assert trained is True
            raise ValueError("target branch is still zero")

    with pytest.raises(ValueError, match="still zero"):
        _StudentSampler(Adapter())


def test_student_rejects_weight_mutation(tmp_path):
    checkpoint(tmp_path, student=True)
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights differ"):
        checkpoint_contract(tmp_path, "snapflow_student")

import numpy as np
import pytest

from dexinf.models.pi05.distillation_inference import NOISE_PROTOCOL, paired_noise
from tools.diagnostics.pi05_distillation_latency import (
    _validate_final_action_pair,
    request_ids,
    summarize,
    validate_api_response,
    validate_capabilities,
)


def test_final_action_exactness_accepts_real_openpi_float64_transform_and_rejects_change():
    transforms = pytest.importorskip("openpi.transforms")
    libero_policy = pytest.importorskip("openpi.policies.libero_policy")
    normalize = pytest.importorskip("openpi.shared.normalize")

    normalized = np.linspace(-1.0, 1.0, 10 * 32, dtype=np.float32).reshape(10, 32)
    stats = normalize.NormStats(
        mean=np.zeros(32, dtype=np.float64),
        std=np.ones(32, dtype=np.float64),
        q01=np.linspace(-2.0, -1.0, 32, dtype=np.float64),
        q99=np.linspace(1.0, 2.0, 32, dtype=np.float64),
    )
    unnormalized = transforms.Unnormalize({"actions": stats}, use_quantiles=True)(
        {"actions": normalized}
    )
    final_actions = libero_policy.LiberoOutputs()(unnormalized)["actions"]

    assert final_actions.shape == (10, 7)
    assert final_actions.dtype == np.float64
    _validate_final_action_pair(final_actions, final_actions.copy(), context="real OpenPI output")

    changed = final_actions.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], np.inf)
    with pytest.raises(RuntimeError, match=r"bitwise_equal=False, differing_bytes=[1-9]"):
        _validate_final_action_pair(final_actions, changed, context="real OpenPI output")
    with pytest.raises(RuntimeError, match=r"expected_dtype=float64"):
        _validate_final_action_pair(
            final_actions.astype(np.float32),
            final_actions.astype(np.float32),
            context="wrong pre-HTTP dtype",
        )


def test_summary_uses_linear_percentiles_and_rejects_invalid_samples():
    result = summarize([1.0, 2.0, 10.0, 20.0])
    assert result["p50_ms"] == pytest.approx(6.0)
    assert result["p99_ms"] == pytest.approx(19.7)
    assert result["percentile_method"] == "numpy.percentile(method=linear)"
    for invalid in ([], [0.0], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            summarize(invalid)


def test_request_sequence_is_arm_independent_and_bounded():
    expected = ["fixed/latency/sample/0000", "fixed/latency/sample/0001"]
    assert request_ids("fixed", "sample", 2) == expected
    with pytest.raises(ValueError):
        request_ids("fixed", "unknown", 2)


def test_api_contract_requires_independent_identity_runtime_nfe_and_noise():
    capabilities = {
        "bundle_sha256": "a" * 64,
        "runtime": "pi05-pytorch-distillation",
        "sampling_steps": 1,
        "noise_mode": "request_local",
        "noise_protocol": NOISE_PROTOCOL,
        "noise_seed": 7,
    }
    validate_capabilities(capabilities, arm="snapflow_student", identity="a" * 64, seed=7)
    for key, value in (
        ("bundle_sha256", "b" * 64),
        ("sampling_steps", 10),
        ("noise_mode", "sampled"),
        ("runtime", "other"),
    ):
        corrupt = dict(capabilities)
        corrupt[key] = value
        with pytest.raises(ValueError):
            validate_capabilities(corrupt, arm="snapflow_student", identity="a" * 64, seed=7)


def test_api_response_requires_actual_paired_noise_and_finite_actions():
    request_id = "fixed/latency/sample/0000"
    _, noise_hash = paired_noise(request_id, 7)
    response = {
        "schema_version": 1,
        "model_id": "pi05-libero",
        "bundle_sha256": "a" * 64,
        "request_id": request_id,
        "shape": [10, 7],
        "noise_sha256": noise_hash,
        "actions": np.zeros((10, 7), dtype=np.float32).tolist(),
    }
    actions = validate_api_response(
        response, identity="a" * 64, request_id=request_id, expected_noise_sha256=noise_hash
    )
    assert actions.shape == (10, 7) and actions.dtype == np.float32
    for corruption in (None, "f" * 64):
        invalid = dict(response, noise_sha256=corruption)
        with pytest.raises(ValueError):
            validate_api_response(
                invalid, identity="a" * 64, request_id=request_id, expected_noise_sha256=noise_hash
            )
    nonfinite = dict(response, actions=np.full((10, 7), np.nan).tolist())
    with pytest.raises(ValueError):
        validate_api_response(
            nonfinite, identity="a" * 64, request_id=request_id, expected_noise_sha256=noise_hash
        )

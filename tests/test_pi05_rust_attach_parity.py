import json

import numpy as np
import pytest

from dexinf.artifacts import hash_file, write_json
from tools.diagnostics.pi05_rust_attach_parity import checked_record


@pytest.fixture
def saved_smoke(tmp_path):
    smoke, fixtures = tmp_path / "smoke", tmp_path / "fixtures"
    smoke.mkdir()
    fixtures.mkdir()
    write_json(fixtures / "request0.json", {"instruction": "goal"})
    np.arange(320, dtype="<f4").tofile(fixtures / "noise.f32")
    normalized = np.arange(320, dtype="<f4")
    reference = tmp_path / "normalized.f32"
    normalized.tofile(reference)
    actions = np.arange(70, dtype="<f4").reshape(10, 7)
    actions.tofile(fixtures / "expected0.actions.f32")
    noise = hash_file(fixtures / "noise.f32")
    bundle, model = "a" * 64, "b" * 64
    write_json(
        smoke / "fixed.json",
        {"actions": actions.tolist(), "bundle_sha256": bundle, "diagnostic_noise_sha256": noise},
    )
    write_json(
        smoke / "fixed-trace.jsonl",
        {
            "normalized_actions": normalized.tolist(),
            "bundle_sha256": bundle,
            "noise_mode": "fixed",
            "noise_sha256": noise,
        },
    )
    # The real diagnostic stores one JSON object per line.
    trace = json.loads((smoke / "fixed-trace.jsonl").read_text())
    (smoke / "fixed-trace.jsonl").write_text(json.dumps(trace) + "\n")
    write_json(
        smoke / "model.json",
        {"bundle_sha256": bundle, "source_model_sha256": model, "runtime": "pi05-rust-libtorch"},
    )
    summary = {
        "scope": "pi05-rust-execution-bundle-cli-http-smoke",
        "passed": True,
        "normalized_320_bitwise_equal": True,
        "final_70_bitwise_equal": True,
        "bundle_sha256": bundle,
        "source_model_sha256": model,
        "noise_sha256": noise,
        "request_sha256": hash_file(fixtures / "request0.json"),
        "normalized_reference_sha256": hash_file(reference),
        "evidence_sha256": {p.name: hash_file(p) for p in smoke.iterdir()},
    }
    write_json(smoke / "summary.json", summary)
    return {"family": "pi05", "source": {"model_sha256": model}}, bundle, smoke, fixtures, reference


def test_real_output_coverage_preserves_quality_pending(saved_smoke):
    record = checked_record(*saved_smoke)
    assert record["coverage"]["normalized_shape"] == [10, 32]
    assert record["coverage"]["final_shape"] == [10, 7]
    assert record["quality_claim"] is False


@pytest.mark.parametrize("field", ["bundle_sha256", "source_model_sha256", "noise_sha256"])
def test_rejects_mismatched_identity(saved_smoke, field):
    smoke = saved_smoke[2]
    summary = json.loads((smoke / "summary.json").read_text())
    summary[field] = "c" * 64
    write_json(smoke / "summary.json", summary)
    with pytest.raises(ValueError):
        checked_record(*saved_smoke)


def test_rejects_padded_dimension_difference_despite_passing_label(saved_smoke):
    smoke = saved_smoke[2]
    path = smoke / "fixed-trace.jsonl"
    trace = json.loads(path.read_text())
    trace["normalized_actions"][-1] += 1
    path.write_text(json.dumps(trace) + "\n")
    summary = json.loads((smoke / "summary.json").read_text())
    summary["evidence_sha256"][path.name] = hash_file(path)
    write_json(smoke / "summary.json", summary)
    with pytest.raises(ValueError, match="Full normalized output"):
        checked_record(*saved_smoke)


def test_rejects_changed_raw_output(saved_smoke):
    (saved_smoke[2] / "fixed.json").write_text("{}")
    with pytest.raises(ValueError, match="Smoke evidence changed"):
        checked_record(*saved_smoke)

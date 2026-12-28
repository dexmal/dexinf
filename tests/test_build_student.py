"""Student build routing and proof checks (no GPU/ML stack)."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dexinf.build import core


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "student"
    path.mkdir()
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "model_package",
                "variant": "snapflow1",
                "distillation": {"recipe": {"precision_policy": "bf16_mixed"}},
            }
        )
    )
    return SimpleNamespace(
        path=path,
        definition={
            "model_id": "dm05-robotwin2",
            "family": "dm05",
            "cameras": ["head", "left", "right"],
            "chunk_size": 50,
            "sampling": {"method": "snapflow1", "steps": 1},
        },
        effective_config={"chunk_size": 50},
        identity={"model_sha256": "a" * 64, "files": {"model.safetensors": {"sha256": "b" * 64}}},
    )


def proof(source):
    return {
        "verification": "loaded_student_target_time_weights",
        "model_sha256": source.identity["model_sha256"],
        "source_model_sha256": "b" * 64,
        "checkpoint_manifest_sha256": hashlib.sha256(
            (source.path / "manifest.json").read_bytes()
        ).hexdigest(),
        "sampling": {"method": "snapflow1", "steps": 1},
        "chunk_size": 50,
        "precision_policy": "bf16_mixed",
        "target_time": {
            f"model.target_time_mlp.{p}.{n}": {
                "shape": [16, 16] if n == "weight" else [16],
                "dtype": "torch.bfloat16",
                "sha256": "c" * 64,
            }
            for p in ("in_proj", "out_proj")
            for n in ("weight", "bias")
        },
    }


def test_bf16_student_build_requires_actual_worker_proof_and_never_calls_legacy_loader(
    source, tmp_path, monkeypatch
):
    monkeypatch.setattr(core, "resolve_source", lambda _: tmp_path)
    calls = []

    def run(self, module, args, **kwargs):
        raise AssertionError(f"Legacy upstream module invoked directly: {module}")

    def worker_call(self, operation, request):
        calls.append((operation, request))
        if operation == "probe":
            return {"build_metadata": {"tensorrt": "10.8.0.43"}}
        if operation == "verify-student":
            return proof(source)
        assert operation == "build-vision"
        argv = request["argv"]
        Path(argv[argv.index("--engine-path") + 1]).write_bytes(b"test-fixture-only-engine")
        return {"student_verification": proof(source)}

    monkeypatch.setattr(core._Runner, "worker", worker_call)
    monkeypatch.setattr(core._Runner, "run", run)
    result = core.build_model(
        source, plan="bf16_mixed", target="nvidia/rtx4090d", out=tmp_path / "out"
    )
    assert [item[0] for item in calls] == ["probe", "verify-student", "build-vision"]
    assert calls[-1][1]["sampling_mode"] == "snapflow1"
    assert calls[-1][1]["diffusion_steps"] == 1
    record = result.components["student_verification"]
    payload = (Path(result.output_dir) / record["path"]).read_bytes()
    assert json.loads(payload) == proof(source)
    assert hashlib.sha256(payload).hexdigest() == record["sha256"]
    assert result.status == "candidate" and "native_runtime_and_weight_pack" in result.pending


def test_proof_cannot_publish_claimed_identity_or_missing_target(source, tmp_path):
    wrong = proof(source)
    wrong["source_model_sha256"] = "d" * 64
    with pytest.raises(core.BuildError, match="resolved source"):
        core._student_verification_record(wrong, source, tmp_path / "out")
    wrong = proof(source)
    wrong["target_time"].pop("model.target_time_mlp.out_proj.bias")
    with pytest.raises(core.BuildError, match="four target-time"):
        core._student_verification_record(wrong, source, tmp_path / "out")
    assert not (tmp_path / "out").exists()

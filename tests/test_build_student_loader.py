"""Real tiny DM05 student loading; no CUDA or serialized TensorRT fixtures."""

# ruff: noqa: E402
import hashlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("opendm")

from dexinf.build.core import _model_contract
from dexinf.distill.config import SnapFlowRecipe
from dexinf.distill.export import export_student
from dexinf.models import get_definition, resolve_model
from dexinf.models.dm05.snapflow import DM05DistillationAdapter, TARGET_KEYS
from dexinf.integrations.opendm import student
from test_snapflow_dm05 import _source, _tiny_model


@pytest.fixture
def package(tmp_path):
    model = _tiny_model().to(torch.bfloat16)
    recipe = SnapFlowRecipe(
        steps=1, export_every=1, precision_policy="bf16_mixed", ae_gradient_checkpointing=False
    )
    adapter = DM05DistillationAdapter(model, get_definition("dm05-libero"), recipe)
    with torch.no_grad():
        # Distinct nonzero exported values exercise all four restored tensors.
        for index, parameter in enumerate(adapter.model.model.target_time_mlp.parameters()):
            parameter.copy_(
                torch.arange(parameter.numel()).reshape(parameter.shape) / 100 + index + 1
            )
    path = export_student(
        adapter,
        tmp_path / "student",
        source=_source(adapter, tmp_path / "teacher"),
        step=1,
        data_digest="fixture-only",
    )
    return resolve_model(path), adapter


def test_strict_student_restores_all_four_bf16_tensors(package):
    source, original = package
    loaded, proof = student.load_student(_model_contract(source))
    assert set(proof["target_time"]) == TARGET_KEYS
    for name in TARGET_KEYS:
        expected = original.model.state_dict()[name].detach().contiguous()
        actual = loaded.state_dict()[name].detach().contiguous()
        assert torch.equal(actual, expected)
        assert (
            proof["target_time"][name]["sha256"]
            == hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest()
        )
    assert loaded.config.sampling_mode == "snapflow1"


def test_student_identity_and_chunk_cannot_be_overridden(package):
    source, _ = package
    request = _model_contract(source)
    with pytest.raises(ValueError, match="source_model_sha256"):
        student.load_student({**request, "source_model_sha256": "0" * 64})
    with pytest.raises(ValueError, match="chunk_size"):
        student.load_student({**request, "chunk_size": 50})
    with pytest.raises(ValueError, match="image count"):
        student.load_student({**request, "num_images": 3})


def test_original_vision_entrypoint_receives_loaded_student_with_target_weights(
    package, monkeypatch
):
    source, _ = package
    calls = []
    upstream = SimpleNamespace(__name__="fixture_upstream", load_dm05_model_for_inference=None)

    def original_main():
        loaded = upstream.load_dm05_model_for_inference(
            str(source.path), dtype=torch.float16, trust_remote_code=True
        )
        calls.append(loaded)
        assert (
            set(name for name in loaded.state_dict() if name.startswith("model.target_time_mlp."))
            == TARGET_KEYS
        )
        assert loaded.model.target_time_mlp.out_proj.weight.count_nonzero() > 0

    upstream.main = original_main
    original_import = student.importlib.import_module
    monkeypatch.setattr(
        student.importlib,
        "import_module",
        lambda name, *args, **kwargs: upstream
        if name == "opendm.infer.build_vision_trt"
        else original_import(name, *args, **kwargs),
    )
    result = student.run_component("build-vision", {**_model_contract(source), "argv": []})
    assert len(calls) == 1
    assert (
        result["student_verification"]["target_time"]["model.target_time_mlp.out_proj.weight"][
            "dtype"
        ]
        == "torch.bfloat16"
    )
    assert upstream.load_dm05_model_for_inference is None  # scoped patch restored

"""Actual upstream updates, historical LR anchors and CPU DDP integration."""

import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from dexinf.distill.config import SnapFlowRecipe


def historical_recipe(**overrides):
    values = dict(
        optim="muon_adamw",
        learning_rate=2e-5,
        weight_decay=1e-10,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_lr_scale=1.0,
        muon_moonlight_coefficient=0.2,
        scheduler="cosine_with_min_lr",
        scheduler_steps=30000,
        warmup_steps=1000,
        min_lr_rate=0.1,
        ae_gradient_checkpointing=False,
    )
    return SnapFlowRecipe(**{**values, **overrides})


def test_recipe_legacy_defaults_and_full_warmup_on_short_probe():
    default = SnapFlowRecipe()
    assert (
        default.optim,
        default.optimizer_parameter_policy,
        default.adam_beta2,
        default.weight_decay,
        default.scheduler,
        default.warmup_steps,
    ) == ("adamw", "direct", 0.999, 0.01, "constant", 0)
    probe = historical_recipe(steps=100)
    assert probe.warmup_steps == 1000 and probe.scheduler_steps == 30000
    for bad in (
        {"optim": "unknown"},
        {"scheduler": "unknown"},
        {"adam_beta2": 1},
        {"muon_ns_steps": 0},
        {"scheduler_steps": 99},
        {"min_lr_rate": -0.1},
        {"optimizer_parameter_policy": "unknown"},
        {"diffusion_state_precision": "unknown"},
    ):
        with pytest.raises(ValueError):
            historical_recipe(steps=100, **bad)
    with pytest.raises(ValueError, match="bf16_mixed"):
        historical_recipe(precision_policy="fp32_mixed", optimizer_parameter_policy="fp32_master")
    with pytest.raises(ValueError, match="FSDP1"):
        historical_recipe(distributed="fsdp1", optimizer_parameter_policy="fp32_master")


def test_fp32_master_matches_fp32_adamw_and_preserves_none_grad_semantics():
    torch = pytest.importorskip("torch")
    from dexinf.distill.optimizer import FP32MasterOptimizer, build_optimizer, prepare_optimizer

    model = torch.nn.Linear(3, 2).to(torch.bfloat16)
    initial = {
        name: parameter.detach().float().clone() for name, parameter in model.named_parameters()
    }
    recipe = SnapFlowRecipe(
        precision_policy="bf16_mixed",
        optimizer_parameter_policy="fp32_master",
        learning_rate=0.01,
        weight_decay=0.0,
    )
    record = prepare_optimizer(model, recipe)
    optimizer = build_optimizer(model, recipe)
    assert isinstance(optimizer, FP32MasterOptimizer)
    assert record["parameter_policy"] == "fp32_master"
    assert record["working_parameter_dtypes"] == ["torch.bfloat16"]
    assert record["master_parameter_dtype"] == "torch.float32"
    assert optimizer.param_groups is optimizer.inner.param_groups
    assert optimizer.state is optimizer.inner.state

    reference = torch.nn.Linear(3, 2)
    with torch.no_grad():
        for (name, parameter), expected in zip(model.named_parameters(), reference.parameters()):
            expected.copy_(initial[name])
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, weight_decay=0.0)
    before_bias = initial["bias"].clone()
    for step in range(3):
        model.weight.grad = torch.full_like(model.weight, 0.25 + step)
        model.bias.grad = None
        reference.weight.grad = model.weight.grad.float()
        reference.bias.grad = None
        optimizer.step()
        expected_optimizer.step()
        torch.testing.assert_close(optimizer.master_parameters[0], reference.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            model.weight.float(), reference.weight.to(torch.bfloat16).float(), rtol=0, atol=0
        )
        torch.testing.assert_close(optimizer.master_parameters[1], before_bias, rtol=0, atol=0)
        optimizer.zero_grad(set_to_none=True)
        expected_optimizer.zero_grad(set_to_none=True)
        assert model.weight.grad is None and optimizer.master_parameters[0].grad is None
    assert optimizer._gradient_buffers[0] is not None
    assert optimizer._gradient_buffers[1] is None


def test_fp32_master_scheduler_updates_the_actual_inner_optimizer():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from dexinf.distill.optimizer import build_optimizer, build_scheduler

    model = torch.nn.Linear(2, 2, bias=False).to(torch.bfloat16)
    recipe = historical_recipe(
        steps=3,
        scheduler_steps=30000,
        optim="adamw",
        precision_policy="bf16_mixed",
        optimizer_parameter_policy="fp32_master",
    )
    optimizer = build_optimizer(model, recipe)
    scheduler = build_scheduler(optimizer, recipe)
    assert optimizer.param_groups[0]["lr"] == 0
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-8)
    assert optimizer.inner.param_groups[0]["lr"] == pytest.approx(2e-8)


def test_default_adamw_actual_updates_match_previous_torch_default():
    torch = pytest.importorskip("torch")
    from dexinf.distill.optimizer import build_optimizer, learning_rate_for_update

    model = torch.nn.Linear(3, 2)
    reference = copy.deepcopy(model)
    recipe = SnapFlowRecipe()
    actual = build_optimizer(model, recipe)
    expected = torch.optim.AdamW(reference.parameters(), lr=2e-5, weight_decay=0.01)
    for step in range(3):
        for a, b in zip(model.parameters(), reference.parameters()):
            a.grad = torch.full_like(a, 0.2 + step)
            b.grad = a.grad.clone()
        assert learning_rate_for_update(actual, recipe, step) == 2e-5
        actual.step()
        expected.step()
    for a, b in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_historical_scheduler_starts_zero_and_preserves_30k_domain():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from dexinf.distill.optimizer import build_scheduler, learning_rate_for_update

    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=2e-5)
    recipe = historical_recipe(steps=100)
    scheduler = build_scheduler(optimizer, recipe)
    # step1/2/3 recovered from the formal historical worker log; later anchors
    # verify a 100-step probe still has the original 1000/30000 schedule.
    anchors = {0: 0.0, 1: 2e-8, 2: 4e-8, 99: 1.98e-6, 1000: 2e-5, 15500: 1.1e-5, 30000: 2e-6}
    for completed in range(30001):
        if completed in anchors:
            assert learning_rate_for_update(optimizer, recipe, completed) == pytest.approx(
                anchors[completed]
            )
        optimizer.step()
        scheduler.step()
    legacy = SnapFlowRecipe(steps=100, warmup_steps=1000)
    assert learning_rate_for_update(optimizer, legacy, 0) == pytest.approx(2e-8)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_real_dm05_muon_selection_and_actual_updates_match_upstream(dtype_name):
    torch = pytest.importorskip("torch")
    pytest.importorskip("opendm")
    from test_snapflow_dm05 import _tiny_model
    from dexinf.models import get_definition
    from dexinf.models.dm05.snapflow import DM05DistillationAdapter
    from dexinf.distill.method import DistillationModule
    from dexinf.distill.optimizer import _muon_module, build_optimizer, prepare_optimizer

    recipe = historical_recipe(steps=3, batch_size=2, precision_policy="fp32_mixed")
    adapter = DM05DistillationAdapter(
        _tiny_model().to(getattr(torch, dtype_name)), get_definition("dm05-libero"), recipe
    )
    model = DistillationModule(adapter, recipe)
    reference = copy.deepcopy(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    record = prepare_optimizer(model, recipe)
    selected = record["muon_parameter_names"]
    assert selected and all(".model.action_expert.layers." in name for name in selected)
    assert not any(
        "vlm" in name or "target_time" in name or "action_in_proj" in name for name in selected
    )
    assert any(
        "target_time_mlp.out_proj.weight" in name for name in record["adamw_parameter_names"]
    )
    upstream = _muon_module()
    assert set(upstream.mark_muon_parameters(reference)) == set(selected)
    actual = build_optimizer(model, recipe)
    expected = upstream.MuonAdamW(
        reference,
        lr=2e-5,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_lr_scale=1.0,
        muon_moonlight_coefficient=0.2,
    )
    generator = torch.Generator().manual_seed(17)
    for _ in range(3):
        for a, b in zip(model.parameters(), reference.parameters()):
            if a.requires_grad:
                a.grad = torch.randn(a.shape, generator=generator, dtype=a.dtype)
                b.grad = a.grad.clone()
        actual.step()
        expected.step()
    for (name, a), b in zip(model.named_parameters(), reference.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        if not a.requires_grad:
            torch.testing.assert_close(a, before[name], rtol=0, atol=0)
    assert any(
        not torch.equal(before[name], p) for name, p in model.named_parameters() if name in selected
    )
    assert any(
        not torch.equal(before[name], p)
        for name, p in model.named_parameters()
        if "target_time_mlp.out_proj.weight" in name
    )


def test_fp32_master_preserves_real_dm05_muon_selection_and_copyback():
    torch = pytest.importorskip("torch")
    pytest.importorskip("opendm")
    from test_snapflow_dm05 import _tiny_model
    from dexinf.models import get_definition
    from dexinf.models.dm05.snapflow import DM05DistillationAdapter
    from dexinf.distill.method import DistillationModule
    from dexinf.distill.optimizer import FP32MasterOptimizer, build_optimizer, prepare_optimizer

    recipe = historical_recipe(
        steps=1,
        batch_size=2,
        precision_policy="bf16_mixed",
        optimizer_parameter_policy="fp32_master",
    )
    adapter = DM05DistillationAdapter(
        _tiny_model().to(torch.bfloat16), get_definition("dm05-libero"), recipe
    )
    model = DistillationModule(adapter, recipe)
    record = prepare_optimizer(model, recipe)
    optimizer = build_optimizer(model, recipe)
    assert isinstance(optimizer, FP32MasterOptimizer)
    assert len(optimizer.inner.param_groups[1]["params"]) == len(record["muon_parameter_names"])
    assert optimizer.inner.param_groups[1]["muon_shapes"] == [
        tuple(record["muon_parameter_shapes"][name]) for name in record["muon_parameter_names"]
    ]
    before = [parameter.detach().clone() for parameter in optimizer.master_parameters]
    generator = torch.Generator().manual_seed(23)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.randn(
                parameter.shape, generator=generator, dtype=parameter.dtype
            )
    optimizer.step()
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, optimizer.master_parameters, strict=True)
    )
    for working, master in zip(
        optimizer.working_parameters, optimizer.master_parameters, strict=True
    ):
        torch.testing.assert_close(
            working.float(), master.to(torch.bfloat16).float(), rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "parameter_policy,diffusion_state_precision",
    [("direct", "working"), ("fp32_master", "working"), ("fp32_master", "fp32")],
)
def test_two_rank_cpu_ddp_muon_real_forward_warmup_and_export(
    tmp_path, parameter_policy, diffusion_state_precision
):
    pytest.importorskip("torch")
    pytest.importorskip("opendm")
    from safetensors.torch import load_file
    from test_snapflow_runner import _inputs

    source, data = _inputs(tmp_path, batch_count=4)
    script = tmp_path / "worker.py"
    script.write_text(
        "from dexinf.distill import run_distillation\n"
        "from dexinf.distill.config import SnapFlowRecipe\nimport json,sys\n"
        "run_distillation(sys.argv[1], SnapFlowRecipe(**json.loads(sys.argv[4])), sys.argv[2], sys.argv[3], device='cpu')\n"
    )
    recipe = historical_recipe(
        batch_size=2,
        steps=3,
        export_every=3,
        precision_policy="bf16_mixed" if parameter_policy == "fp32_master" else "fp32_mixed",
        optimizer_parameter_policy=parameter_policy,
        diffusion_state_precision=diffusion_state_precision,
        distributed="ddp",
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    run = tmp_path / f"ddp-run-{parameter_policy}-{diffusion_state_precision}"
    source_root = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--rdzv-backend=static",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            "--nnodes=1",
            "--nproc-per-node=2",
            str(script),
            str(source.path),
            str(data),
            str(run),
            json.dumps(recipe.to_dict()),
        ],
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": source_root + os.pathsep + os.environ.get("PYTHONPATH", ""),
        },
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads((run / "run.json").read_text())
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert (
        record["status"] == "completed"
        and record["optimizer_steps"] == 3
        and record["world_size"] == 2
    )
    assert [item["learning_rate"] for item in metrics] == pytest.approx([0, 2e-8, 4e-8])
    for item in metrics:
        assert item["fm_loss"] is not None and item["shortcut_loss"] is not None
        reconstructed = (
            item["fm_loss"] * item["fm_samples"]
            + recipe.shortcut_weight * item["shortcut_loss"] * item["shortcut_samples"]
        ) / (item["fm_samples"] + item["shortcut_samples"])
        assert item["loss"] == pytest.approx(reconstructed)
    assert record["optimizer"]["muon_parameter_names"]
    assert record["optimizer"]["parameter_policy"] == parameter_policy
    expected_dtype = (
        "torch.float32"
        if diffusion_state_precision == "fp32"
        else ("torch.bfloat16" if parameter_policy == "fp32_master" else "torch.float32")
    )
    assert record["training_tensor_precision"] == {
        "model_working_parameters": "torch.bfloat16"
        if parameter_policy == "fp32_master"
        else "torch.float32",
        "pixel_values": "torch.bfloat16" if parameter_policy == "fp32_master" else "torch.float32",
        "action": expected_dtype,
        "noise_time_state_target": expected_dtype,
        "loss_reduction": "torch.float32",
    }
    assert record["optimizer"]["scheduler"]["training_steps"] == 30000
    first = load_file(source.path / "model.safetensors")
    last = load_file(run / "checkpoint-00000003/model.safetensors")
    import torch

    target = "model.target_time_mlp.out_proj.weight"
    assert torch.count_nonzero(last[target]) > 0
    selected = record["optimizer"]["muon_parameter_names"]
    assert any(
        not torch.equal(
            first[name.removeprefix("adapter.model.")], last[name.removeprefix("adapter.model.")]
        )
        for name in selected
    )
    manifest = json.loads((run / "checkpoint-00000003/manifest.json").read_text())
    assert manifest["distillation"]["recipe"]["optimizer_parameter_policy"] == parameter_policy
    assert (
        manifest["distillation"]["recipe"]["diffusion_state_precision"] == diffusion_state_precision
    )
    assert (
        "dexinf.distill.optimizer" in manifest["distillation"]["implementation"]["dexinfer_sources"]
    )

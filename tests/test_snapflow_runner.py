"""Run real, tiny DM05 training through the public prepared-data runner."""

# ruff: noqa: E402
import os
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("opendm")

from safetensors.torch import save_file
from dexinf.models import resolve_model
from dexinf.distill import run_distillation
from dexinf.distill._io import file_record, read_json, write_json
from dexinf.distill.config import SnapFlowRecipe
from test_snapflow_dm05 import _batch, _tiny_model
from dexinf.models import get_definition


def _inputs(tmp_path, batch_count=2):
    base = tmp_path / "base"
    base.mkdir()
    _tiny_model().save_pretrained(base, safe_serialization=True)
    for name in (
        "norm_stats.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
    ):
        write_json(base / name, {"fixture": name})
    (base / "chat_template.jinja").write_text("fixture")
    definition = get_definition("dm05-libero")
    effective = read_json(base / "config.json")
    effective["chunk_size"] = definition["chunk_size"]
    effective["dexinfer"] = {
        key: definition[key]
        for key in (
            "model_id",
            "family",
            "cameras",
            "image_prompts",
            "state_dim",
            "action_dim",
            "chunk_size",
            "add_state",
            "sampling",
        )
    }
    manifest = {
        "schema_version": 1,
        "kind": "model_package",
        "model_id": "dm05-libero",
        "family": "dm05",
        "variant": "base",
        "definition": definition,
        "effective_config": effective,
        "source": {"revision": "tiny-test"},
        "files": {p.name: file_record(p) for p in base.iterdir()},
    }
    write_json(base / "manifest.json", manifest)
    source = resolve_model(base)
    data = tmp_path / "data"
    data.mkdir()
    batches = []
    for index in range(batch_count):
        path = data / f"batch-{index}.safetensors"
        save_file(_batch(), str(path))
        batches.append(
            {
                "path": path.name,
                **file_record(path),
                "samples": [
                    {"dataset": "tiny", "episode": index, "frame": frame} for frame in range(2)
                ],
            }
        )
    contract = {
        key: definition[key]
        for key in ("cameras", "state_dim", "action_dim", "chunk_size", "add_state")
    }
    contract.update(
        internal_action_dim=32,
        normalization="q01_q99",
        state_clip=True,
        history=False,
        source_files={
            name: source.identity["files"][name]["sha256"]
            for name in (
                "norm_stats.json",
                "tokenizer.json",
                "processor_config.json",
                "chat_template.jinja",
            )
        },
    )
    write_json(
        data / "manifest.json",
        {
            "schema_version": 1,
            "kind": "snapflow_prepared_batches",
            "model_id": "dm05-libero",
            "source_model_sha256": source.identity["model_sha256"],
            "preprocessing": contract,
            "dataset_revision": "tiny-fixture",
            "transform_revision": "fixture-v1",
            "episode_tail_policy": "full-chunks-only",
            "batches": batches,
        },
    )
    return source, data


def test_prepared_run_short_window_export_and_warm_start(tmp_path):
    source, data = _inputs(tmp_path)
    recipe = SnapFlowRecipe(
        batch_size=2,
        steps=2,
        export_every=1,
        gradient_accumulation_steps=3,
        precision_policy="fp32_mixed",
        ae_gradient_checkpointing=False,
        shortcut_weight=2.0,
        shortcut_weight_schedule="linear",
        shortcut_weight_start=0.1,
        shortcut_weight_start_step=0,
        shortcut_weight_end_step=1,
        weight_ema_decay=0.5,
        weight_ema_start_step=1,
    )
    run = run_distillation(source, recipe, data, tmp_path / "run", device="cpu")
    record = read_json(run / "run.json")
    assert record["status"] == "completed"
    assert record["optimizer_steps"] == 2
    assert record["sample_exposures"] == 8
    assert record["suffix_sample_equivalent"] == 16
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [item["shortcut_weight"] for item in metrics] == pytest.approx([0.1, 2.0])
    assert len(record["checkpoints"]) == 2
    for candidate in record["checkpoints"]:
        resolved = resolve_model(run / candidate["path"])
        assert resolved.identity["model_sha256"] == candidate["model_sha256"]
    assert len(record["ema_checkpoints"]) == 2
    assert record["ema_checkpoints"][-1]["postprocess"] == {
        "kind": "training_weight_ema",
        "decay": 0.5,
        "start_step": 1,
        "last_step": 2,
        "updates": 1,
        "accumulator_dtype": "torch.float32",
        "scope": "trainable_parameters",
        "parameter_tensors": record["optimizer"]["trainable_parameter_tensors"],
        "parameter_numel": record["optimizer"]["trainable_numel"],
    }
    ema_manifest = read_json(run / record["ema_checkpoints"][-1]["path"] / "manifest.json")
    assert (
        ema_manifest["distillation"]["postprocess"] == record["ema_checkpoints"][-1]["postprocess"]
    )
    assert ema_manifest["distillation"]["quality_status"] == "unvalidated_postprocess"
    assert (
        record["ema_checkpoints"][-1]["weights_sha256"]
        != record["checkpoints"][-1]["weights_sha256"]
    )
    recipe = SnapFlowRecipe(
        batch_size=2,
        steps=1,
        export_every=1,
        precision_policy="fp32_mixed",
        ae_gradient_checkpointing=False,
    )
    second = run_distillation(
        source,
        recipe,
        data,
        tmp_path / "warm",
        device="cpu",
        init_from=run / record["checkpoints"][-1]["path"],
    )
    assert read_json(second / "run.json")["optimizer_steps"] == 1
    with pytest.raises(ValueError, match="resume"):
        run_distillation(
            source, recipe, data, tmp_path / "resume", device="cpu", resume_from=second
        )


def test_two_rank_cpu_ddp_real_forward_and_export(tmp_path):
    source, data = _inputs(tmp_path, batch_count=4)
    script = tmp_path / "worker.py"
    script.write_text(
        "from dexinf.distill import run_distillation\nfrom dexinf.distill.config import SnapFlowRecipe\nimport sys\nrun_distillation(sys.argv[1], SnapFlowRecipe(batch_size=2, steps=1, export_every=1, gradient_accumulation_steps=2, precision_policy='fp32_mixed', ae_gradient_checkpointing=False, distributed='ddp'), sys.argv[2], sys.argv[3], device='cpu')\n"
    )
    run = tmp_path / "ddp-run"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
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
        ],
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1])
            + os.pathsep
            + os.environ.get("PYTHONPATH", ""),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = read_json(run / "run.json")
    assert record["status"] == "completed" and record["world_size"] == 2
    assert record["sample_exposures"] == 8
    assert record["suffix_sample_equivalent"] == 16

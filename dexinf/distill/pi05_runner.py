"""Single-GPU PI0.5 SnapFlow distillation runner, retaining official working dtypes.

Exports are complete model weights, not optimizer/RNG resume checkpoints.
Every new invocation starts from the original undistilled conversion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from ._io import now
from .config import load_recipe
from .method import SnapFlowMethod
from .optimizer import build_scheduler
from .pi05_data import (
    PI05LiberoDataset,
    batch_to_device,
    collate_pi05_numpy,
    finalize_pi05_batch,
)
from .pi05_optimizer import PI05MasterAdamW


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def fix_precision():
    # PI0Pytorch's constructor sets high/TF32. Reset AFTER every constructor.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def bootstrap_check(adapter, batch, generator):
    """Compare zero-target velocities and trajectories to raw upstream methods."""
    adapter.eval()
    batch = {**batch, "augment_images": False}
    noise = torch.randn(batch["action"].shape, device=batch["action"].device, generator=generator)
    mask = torch.ones_like(noise, dtype=torch.bool)
    results = []
    with adapter.autocast_context():
        condition = adapter.prepare_condition(batch)
        for t in (1.0, 0.5, 0.1):
            times = torch.full((len(noise),), t, device=noise.device)
            expected = adapter.model.denoise_step(
                condition["state"],
                condition["prefix_pad_masks"],
                condition["past_key_values"],
                noise,
                times,
            )
            actual = adapter.velocity(noise, times, times, condition, mask)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            results.append({"kind": "velocity", "time": t, "max_abs": 0.0})
        for nfe in (1, 10):
            expected = adapter.model.sample_actions(
                noise.device, batch["observation"], noise=noise.clone(), num_steps=nfe
            )
            current = noise.clone()
            dt = torch.tensor(-1.0 / nfe, device=noise.device, dtype=torch.float32)
            t = torch.tensor(1.0, device=noise.device, dtype=torch.float32)
            while t >= -dt / 2:
                times = t.expand(len(noise))
                current = current + dt * adapter.velocity(current, times, times, condition, mask)
                t += dt
            torch.testing.assert_close(current, expected, rtol=0, atol=0)
            results.append({"kind": "trajectory", "nfe": nfe, "max_abs": 0.0})
        # Sharing a prefix across alternate suffix states must not mutate it.
        times = torch.ones(len(noise), device=noise.device)
        first = adapter.velocity(noise, times, times, condition, mask)
        adapter.velocity(-noise, times / 2, times / 2, condition, mask)
        again = adapter.velocity(noise, times, times, condition, mask)
        torch.testing.assert_close(again, first, rtol=0, atol=0)
    adapter.train()
    return {
        "status": "passed",
        "checks": results,
        "suffix_a_b_a_exact": True,
        "scope": "one real batch; full32; raw un-clipped original methods; zero target branch",
    }


def export_student(adapter, source, destination, step, dataset_revision):
    from safetensors.torch import save_model

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    adapter.assert_target_time(trained=True)
    save_model(adapter.model, str(destination / "model.safetensors"))
    source = Path(source)
    config = json.loads((source / "config.json").read_text())
    write(destination / "config.json", config)
    manifest = {
        "schema_version": 1,
        "family": "pi05",
        "kind": "snapflow_student",
        "sampling": "snapflow1",
        "optimizer_step": step,
        "created_at_utc8": now(),
        "definition": adapter.definition,
        "recipe": adapter.recipe.to_dict(),
        "dataset_revision": dataset_revision,
        "source_conversion": json.loads((source / "dexinfer-pi05-conversion.json").read_text()),
        "weights_sha256": sha(destination / "model.safetensors"),
        "resume_semantics": "weights_only_no_optimizer_rng_or_sampler",
    }
    # Norm/tokenizer provenance stays tied to the original teacher. Copy the
    # small assets into each independently loadable student export.
    import shutil

    shutil.copytree(source / "assets", destination / "assets")
    write(destination / "manifest.json", manifest)
    return manifest


def load_student(checkpoint, device="cuda"):
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from safetensors.torch import load_model
    from dexinf.models.pi05.snapflow import PI05DistillationAdapter

    checkpoint = Path(checkpoint)
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    if (
        manifest.get("schema_version") != 1
        or manifest.get("kind") != "snapflow_student"
        or manifest.get("sampling") != "snapflow1"
        or manifest.get("family") != "pi05"
    ):
        raise ValueError("Not a supported PI05 SnapFlow student")
    if sha(checkpoint / "model.safetensors") != manifest["weights_sha256"]:
        raise ValueError("Student weights hash mismatch")
    config = PI05DistillationAdapter._config(None, checkpoint)
    model = PI0Pytorch(config)
    adapter = PI05DistillationAdapter(
        model, manifest["definition"], load_recipe(manifest["recipe"])
    )
    load_model(adapter.model, str(checkpoint / "model.safetensors"), strict=True, device="cpu")
    adapter.assert_target_time(trained=True)
    adapter.to(device).eval()
    fix_precision()
    return adapter


def run(args):
    # JAX is needed for upstream data/transform utilities only. Keep it off the
    # GPU in this PyTorch runner and all spawned data workers.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if os.environ["JAX_PLATFORMS"] != "cpu":
        raise ValueError("PI05 PyTorch distillation requires JAX_PLATFORMS=cpu")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    from dexinf.models.pi05.snapflow import PI05DistillationAdapter

    recipe = load_recipe(args.recipe)
    if (
        recipe.distributed != "none"
        or recipe.gradient_accumulation_steps != 1
        or recipe.batch_size != 4
        or recipe.branch_mode != "mixed"
        or recipe.optim != "adamw"
        or recipe.optimizer_parameter_policy != "fp32_master"
        or recipe.tf32 is not False
        or recipe.time_sampler != "uniform"
    ):
        raise ValueError(
            "PI0.5 runner requires distributed=none, batch_size=4, "
            "gradient_accumulation_steps=1, branch_mode=mixed, optim=adamw, "
            "optimizer_parameter_policy=fp32_master, tf32=false, time_sampler=uniform"
        )
    updates = args.max_updates or recipe.steps
    if not 2 <= updates <= recipe.steps:
        raise ValueError("max_updates must be in [2, recipe.steps]")
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "run-intent.json").open("x") as stream:
        json.dump(
            {
                "created_at_utc8": now(),
                "source": str(Path(args.source).resolve()),
                "recipe": recipe.to_dict(),
                "updates": updates,
                "sample_exposure": updates * 4,
                "fresh_from_original": True,
                "kind": "probe" if updates < recipe.steps else "formal",
            },
            stream,
            indent=2,
        )
    random.seed(recipe.seed)
    np.random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)
    torch.cuda.manual_seed_all(recipe.seed)
    definition = json.loads(Path(args.definition).read_text())
    dataset = PI05LiberoDataset(args.data, args.source, args.data_manifest)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        multiprocessing_context="spawn" if args.workers else None,
        collate_fn=collate_pi05_numpy,
        generator=torch.Generator().manual_seed(recipe.seed),
    )
    adapter = PI05DistillationAdapter.from_checkpoint(
        args.source, definition, recipe, device="cuda"
    )
    fix_precision()
    write(run_dir / "trainable.json", adapter.trainable_summary())
    data_iter = iter(loader)
    first_batch = batch_to_device(finalize_pi05_batch(next(data_iter)), "cuda")
    # Use an independent generator; the probe does not consume training noise.
    bootstrap = bootstrap_check(
        adapter, first_batch, torch.Generator(device="cuda").manual_seed(1001)
    )
    write(run_dir / "bootstrap.json", bootstrap)
    optimizer = PI05MasterAdamW(adapter.model, recipe)
    scheduler = build_scheduler(optimizer.inner, recipe)
    write(run_dir / "optimizer.json", optimizer.summary())
    method = SnapFlowMethod(recipe)
    noise_rng = torch.Generator(device="cuda").manual_seed(recipe.seed + 1)
    time_rng = torch.Generator(device="cuda").manual_seed(recipe.seed + 2)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(1, updates + 1):
        began = time.monotonic()
        if step == 1:
            batch = first_batch
        else:
            try:
                raw = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                raw = next(data_iter)
            batch = batch_to_device(finalize_pi05_batch(raw), "cuda")
        data_seconds = time.monotonic() - began
        optimizer.zero_grad()
        noise = torch.randn(batch["action"].shape, device="cuda", generator=noise_rng)
        times = torch.rand(4, device="cuda", generator=time_rng)
        with adapter.autocast_context():
            output = method.compute_loss(adapter, batch, noise=noise, time_u=times)
        output.loss.backward()
        if step == 1:
            gradients = {
                name: {
                    "dtype": str(p.dtype),
                    "gradient_dtype": str(p.grad.dtype) if p.grad is not None else None,
                    "nonzero_gradient": bool(torch.count_nonzero(p.grad))
                    if p.grad is not None
                    else False,
                }
                for name, p in adapter.model.named_parameters()
                if p.requires_grad
            }
            if any(p.grad is not None for p in adapter._prefix.parameters()):
                raise RuntimeError("Frozen prefix received a gradient")
            if not any(
                v["nonzero_gradient"]
                for n, v in gradients.items()
                if n.startswith("target_time_mlp.out_proj")
            ):
                raise RuntimeError("Target-time output branch received no gradient")
            write(run_dir / "first-backward.json", gradients)
        lr = float(optimizer.param_groups[0]["lr"])
        norm = optimizer.step(recipe.max_grad_norm)
        if scheduler is not None:
            scheduler.step()
        torch.cuda.synchronize()
        metrics = {
            "at_utc8": now(),
            "step": step,
            "samples": step * 4,
            "loss": float(output.loss),
            "fm_loss": float(output.fm_loss),
            "shortcut_loss": float(output.shortcut_loss),
            "velocity_saturation": float(output.saturation_rate),
            "lr": lr,
            "grad_norm": float(norm),
            "data_seconds": data_seconds,
            "step_seconds": time.monotonic() - began,
            "elapsed_seconds": time.monotonic() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "sample_ids": batch["sample_id"],
            "suffix_sample_equivalent": output.suffix_sample_equivalent,
        }
        with (run_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics) + "\n")
        if step <= 3 or step % 10 == 0:
            print(json.dumps(metrics), flush=True)
        if step in (1000, 5000, 15000, 30000, updates):
            export = run_dir / f"step-{step:06d}"
            export_student(adapter, args.source, export, step, dataset.manifest["revision"])
            write(
                run_dir / "latest.json", {"step": step, "checkpoint": str(export), "at_utc8": now()}
            )
    # Re-load the real trained export and compare an exact fixed-noise request.
    adapter.eval()
    expected = adapter.inference_action(
        observation=first_batch["observation"],
        initial_noise=noise,
        action_mask=first_batch["action_mask"],
    )
    restored = load_student(export)
    actual = restored.inference_action(
        observation=first_batch["observation"],
        initial_noise=noise,
        action_mask=first_batch["action_mask"],
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    write(
        run_dir / "completion.json",
        {
            "status": "succeeded",
            "steps": updates,
            "at_utc8": now(),
            "export_reload_exact": True,
            "checkpoint": str(export),
            "quality_evaluated": False,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "data", "data-manifest", "definition", "recipe", "run-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

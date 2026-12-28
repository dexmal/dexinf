#!/usr/bin/env python3
"""Measure unweighted SnapFlow FM and shortcut losses without updating weights."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

import torch

from dexinf.distill._io import hash_file, model_digest, now, read_json, write_json
from dexinf.distill.config import load_recipe
from dexinf.distill.data import PreparedBatches, epoch_batch_indices
from dexinf.distill.method import DistillationModule


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError("At least one branch-loss record is required")
    fm_samples = sum(item["fm_samples"] for item in records)
    shortcut_samples = sum(item["shortcut_samples"] for item in records)
    if not fm_samples or not shortcut_samples:
        raise ValueError("Probe records must cover both FM and shortcut samples")
    fm_mean = sum(item["fm_loss"] * item["fm_samples"] for item in records) / fm_samples
    shortcut_mean = (
        sum(item["shortcut_loss"] * item["shortcut_samples"] for item in records) / shortcut_samples
    )
    ratios = [item["fm_loss"] / item["shortcut_loss"] for item in records]
    return {
        "batches": len(records),
        "fm_samples": fm_samples,
        "shortcut_samples": shortcut_samples,
        "fm_loss_mean": fm_mean,
        "shortcut_loss_mean": shortcut_mean,
        "fm_to_shortcut_loss_ratio_of_means": fm_mean / shortcut_mean,
        "fm_to_shortcut_loss_ratio_median_per_batch": statistics.median(ratios),
        "equal_unweighted_loss_contribution_shortcut_weight": fm_mean / shortcut_mean,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Original DM05 base model")
    parser.add_argument("--student", required=True, help="SnapFlow checkpoint to probe")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batches <= 0 or args.epoch < 0:
        raise ValueError("batches must be positive and epoch must be nonnegative")
    output = Path(args.out).resolve()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Refusing to overwrite probe output: {output}")

    from dexinf.models.dm05.snapflow import DM05DistillationAdapter, resolve_source

    recipe = load_recipe(args.recipe)
    if recipe.branch_mode != "mixed" or not 0 < recipe.fm_fraction < 1:
        raise ValueError("Branch probe requires a mixed recipe covering both branches")
    source = resolve_source(args.model)
    manifest = Path(args.data)
    if manifest.is_dir():
        manifest /= "manifest.json"
    kind = read_json(manifest).get("kind")
    if kind == "snapflow_opendm_raw":
        from dexinf.distill.opendm_data import OpenDMRawBatches

        dataset = OpenDMRawBatches(manifest, source, recipe)
    else:
        dataset = PreparedBatches(manifest, source, recipe)
    indices = epoch_batch_indices(dataset, seed=recipe.seed, epoch=args.epoch, rank=0, world_size=1)
    if args.batches > len(indices):
        raise ValueError("Requested more probe batches than the dataset contains")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA probe requested but CUDA is unavailable")
        torch.cuda.set_device(device)
    torch.manual_seed(recipe.seed)
    adapter = DM05DistillationAdapter.from_source(
        source, recipe, device, Path(args.student).resolve()
    )
    adapter.train()
    module = DistillationModule(adapter, recipe)
    dtype = adapter.model.model.action_in_proj.weight.dtype
    action_dtype = torch.float32 if recipe.diffusion_state_precision == "fp32" else dtype
    # Match the training runner: reset the data/noise RNG after model loading.
    torch.manual_seed(recipe.seed)
    records = []
    with torch.no_grad():
        for ordinal, index in enumerate(indices[: args.batches]):
            batch = dataset.load(index, device=device, dtype=dtype, action_dtype=action_dtype)
            with adapter.autocast_context():
                result = module(batch, branch="mixed")
            if result.fm_loss is None or result.shortcut_loss is None:
                raise RuntimeError("Mixed probe batch did not cover both branches")
            record = {
                "ordinal": ordinal,
                "batch_index": index,
                "fm_loss": float(result.fm_loss),
                "shortcut_loss": float(result.shortcut_loss),
                "fm_samples": result.fm_samples,
                "shortcut_samples": result.shortcut_samples,
                "saturation_rate": float(result.saturation_rate),
            }
            if not all(
                math.isfinite(record[name])
                for name in ("fm_loss", "shortcut_loss", "saturation_rate")
            ):
                raise FloatingPointError("Nonfinite branch probe metric")
            records.append(record)

    student = Path(args.student).resolve()
    student_manifest = read_json(student / "manifest.json")
    result = {
        "schema_version": 1,
        "kind": "snapflow_branch_loss_probe",
        "created_at_utc8": now(),
        "no_grad": True,
        "weights_updated": False,
        "source": source.identity,
        "student": {
            "path": str(student),
            "manifest_sha256": hash_file(student / "manifest.json"),
            "model_sha256": model_digest(student_manifest),
            "weights_sha256": hash_file(student / "model.safetensors"),
        },
        "recipe": recipe.to_dict(),
        "data_manifest": str(manifest.resolve()),
        "data_manifest_sha256": hash_file(manifest),
        "epoch": args.epoch,
        "device": str(device),
        "torch": torch.__version__,
        "records": records,
        "summary": summarize(records),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps(result["summary"], ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

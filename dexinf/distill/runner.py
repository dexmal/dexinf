"""Prepared-batch training, local/torchrun, with full weights-only exports."""

from datetime import timedelta
import os
from pathlib import Path
import time

import torch

from ._io import hash_file, model_digest, now, read_json, write_json
from .config import branches_for_window, load_recipe, shortcut_weight_for_step
from .data import PreparedBatches, epoch_batch_indices
from .ema import WeightEMA
from .method import DistillationModule
from .optimizer import build_optimizer, build_scheduler, learning_rate_for_update, prepare_optimizer


def _wrap(module, recipe, device):
    if recipe.distributed == "none":
        return module
    if recipe.distributed == "ddp":
        return torch.nn.parallel.DistributedDataParallel(
            module,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            # AdaRMS paths can bypass stored static norm parameters. Keep
            # their checkpoint/trainable identity while correctly reducing
            # only parameters participating in this actual forward.
            find_unused_parameters=True,
        )
    if device.type != "cuda":
        raise ValueError("FSDP1 training requires CUDA")
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision

    action_expert = module.adapter.model.model.action_expert

    def auto_wrap(layer, recurse, nonwrapped_numel):
        return True if recurse else layer is action_expert

    mixed_precision = (
        MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        )
        if recipe.precision_policy == "fp32_mixed"
        else None
    )
    # Preserve the recovered placement: complete frozen VLM ignored; one
    # nested full action-expert unit, with projections/target-time at root.
    return FSDP(
        module,
        auto_wrap_policy=auto_wrap,
        ignored_modules=[module.adapter.model.model.vlm],
        use_orig_params=True,
        device_id=device,
        mixed_precision=mixed_precision,
        limit_all_gathers=True,
    )


def _full_model_state(wrapped, recipe):
    if recipe.distributed != "fsdp1":
        module = wrapped.module if hasattr(wrapped, "module") else wrapped
        return module.adapter.model.state_dict()
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        StateDictType,
        FullStateDictConfig,
    )

    with FSDP.state_dict_type(
        wrapped,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        state = wrapped.state_dict()
    return {
        name.removeprefix("adapter.model."): tensor
        for name, tensor in state.items()
        if name.startswith("adapter.model.")
    }


def run_distillation(
    source,
    recipe,
    data,
    run_dir,
    *,
    model_id=None,
    device="cuda",
    init_from=None,
    resume_from=None,
):
    """Train an actual DM05 student; does not submit platform/GPU jobs.

    Called inside an existing local process or torchrun worker. ``init_from``
    reloads student weights into a fresh optimizer; exact resume is rejected.
    """
    if resume_from is not None:
        raise ValueError(
            "Exact optimizer/RNG resume is not implemented; use init_from for weights-only warm start"
        )
    from dexinf.models.dm05.snapflow import DM05DistillationAdapter, resolve_source

    recipe = load_recipe(recipe)
    if recipe.tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = recipe.tf32
        torch.backends.cudnn.allow_tf32 = recipe.tf32
    source = resolve_source(source)
    if model_id is not None and model_id != source.definition["model_id"]:
        raise ValueError("model_id conflicts with the resolved source")
    if source.definition.get("sampling", {}).get("method") == "snapflow1":
        raise ValueError("source must identify the base model; pass a student with init_from")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1 and recipe.distributed == "none":
        raise ValueError("torchrun requires an explicit distributed recipe")
    if world_size == 1 and recipe.distributed != "none":
        raise ValueError("A distributed recipe must be launched with torchrun and WORLD_SIZE>1")
    target_device = torch.device(device)
    if target_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA training requested but CUDA is unavailable")
        index = int(os.environ.get("LOCAL_RANK", target_device.index or 0))
        target_device = torch.device("cuda", index)
        torch.cuda.set_device(target_device)
    created_group = False
    if world_size > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            "nccl" if target_device.type == "cuda" else "gloo",
            timeout=timedelta(minutes=30),
        )
        created_group = True
    run_dir = Path(run_dir).resolve()
    try:
        manifest_path = Path(data)
        if manifest_path.is_dir():
            manifest_path = manifest_path / "manifest.json"
        data_kind = read_json(manifest_path).get("kind")
        if data_kind == "snapflow_opendm_raw":
            from .opendm_data import OpenDMRawBatches

            dataset = OpenDMRawBatches(manifest_path, source, recipe)
        else:
            dataset = PreparedBatches(manifest_path, source, recipe)
        if len(dataset) % world_size:
            raise ValueError(
                "Prepared batch count must be divisible by WORLD_SIZE; no silent tail dropping"
            )
        per_rank = len(dataset) // world_size
        # Fail before loading 12 GB of weights if the final window cannot
        # preserve the exact homogeneous branch ratio.
        remainder = per_rank % recipe.gradient_accumulation_steps
        branches_for_window(recipe, remainder or min(per_rank, recipe.gradient_accumulation_steps))
        if rank == 0:
            run_dir.mkdir(parents=True, exist_ok=False)
        if world_size > 1:
            torch.distributed.barrier()
        torch.manual_seed(recipe.seed)
        adapter = DM05DistillationAdapter.from_source(source, recipe, target_device, init_from)
        adapter.train()
        module = DistillationModule(adapter, recipe)
        optimizer_record = prepare_optimizer(module, recipe)
        wrapped = _wrap(module, recipe, target_device)
        weight_ema = (
            WeightEMA(
                adapter.model,
                decay=recipe.weight_ema_decay,
                start_step=recipe.weight_ema_start_step,
            )
            if recipe.weight_ema_decay is not None
            else None
        )
        if weight_ema is not None and recipe.weight_ema_start_step == 0:
            weight_ema.update(0)
        # Initialization agrees across ranks; noise/data RNG differs by rank.
        torch.manual_seed(recipe.seed + rank)
        optimizer = build_optimizer(wrapped, recipe)
        scheduler = build_scheduler(optimizer, recipe)
        optimizer_record["scheduler"] = {
            "name": recipe.scheduler,
            "training_steps": recipe.scheduler_steps or recipe.steps,
            "warmup_steps": recipe.warmup_steps,
            "min_lr_rate": recipe.min_lr_rate if scheduler is not None else None,
            "initial_lr": float(optimizer.param_groups[0]["lr"]),
            "step_timing": "after_optimizer_step"
            if scheduler is not None
            else "before_optimizer_step_legacy",
        }
        dtype = adapter.model.model.action_in_proj.weight.dtype
        action_dtype = torch.float32 if recipe.diffusion_state_precision == "fp32" else dtype
        run = {
            "schema_version": 1,
            "kind": "snapflow_training_run",
            "status": "running",
            "started_at_utc8": now(),
            "model_id": source.definition["model_id"],
            "source": source.identity,
            "recipe": recipe.to_dict(),
            "optimizer": optimizer_record,
            "environment": {
                "torch": torch.__version__,
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            },
            "data_manifest_digest": dataset.digest,
            "world_size": world_size,
            "init_from": str(init_from) if init_from else None,
            "initial_student_identity": adapter.initial_student_identity,
            "weights_only": True,
            "exact_resume": False,
            "checkpoints": [],
            "ema_checkpoints": [],
            "optimizer_steps": 0,
            "sample_exposures": 0,
            "suffix_sample_equivalent": 0,
            "suffix_invocations_per_rank": 0,
            "training_tensor_precision": {
                "model_working_parameters": str(dtype),
                "pixel_values": str(dtype),
                "action": str(action_dtype),
                "noise_time_state_target": str(action_dtype),
                "loss_reduction": "torch.float32",
            },
        }
        if dataset.manifest.get("schema_version") == 2 and data_kind == "snapflow_opendm_raw":
            run["data_sampling"] = dataset.manifest["batching"]
        if rank == 0:
            write_json(run_dir / "run.json", run)
        step, epoch = 0, 0
        while step < recipe.steps:
            local = epoch_batch_indices(
                dataset, seed=recipe.seed, epoch=epoch, rank=rank, world_size=world_size
            )
            for offset in range(0, per_rank, recipe.gradient_accumulation_steps):
                if step >= recipe.steps:
                    break
                step_started = time.perf_counter()
                data_seconds = 0.0
                indices = local[offset : offset + recipe.gradient_accumulation_steps]
                branches = branches_for_window(recipe, len(indices))
                sizes = [len(dataset.entries[i]["samples"]) for i in indices]
                # Different local sample counts would make DDP's rank mean
                # differ from a global sample mean; reject rather than distort.
                if world_size > 1:
                    counts = [None] * world_size
                    torch.distributed.all_gather_object(counts, sizes)
                    if any(item != sizes for item in counts):
                        raise ValueError("Ranks must have matching microbatch sample counts")
                if recipe.branch_mode == "homogeneous" and len(set(sizes)) != 1:
                    raise ValueError("Homogeneous windows require equal microbatch sizes")
                total = sum(sizes)
                optimizer.zero_grad(set_to_none=True)
                lr = learning_rate_for_update(optimizer, recipe, step)
                shortcut_weight = shortcut_weight_for_step(recipe, step)
                # Accumulate branch losses as sample-weighted sums so the
                # reported FM/shortcut means remain correct across gradient
                # accumulation windows and distributed ranks.
                metrics = torch.zeros(9, dtype=torch.float64, device=target_device)
                for index, branch, count in zip(indices, branches, sizes, strict=True):
                    data_started = time.perf_counter()
                    batch = dataset.load(
                        index,
                        device=target_device,
                        dtype=dtype,
                        action_dtype=action_dtype,
                    )
                    data_seconds += time.perf_counter() - data_started
                    # Keep synchronization on every microstep for the first
                    # implementation; all forwards still use DDP/FSDP normally.
                    with adapter.autocast_context():
                        result = wrapped(
                            batch,
                            branch=branch,
                            shortcut_weight=shortcut_weight,
                        )
                        loss = result.loss * (count / total)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite SnapFlow loss")
                    loss.backward()
                    metrics += torch.tensor(
                        [
                            result.loss.detach().item() * count,
                            result.fm_samples,
                            result.shortcut_samples,
                            result.suffix_sample_equivalent,
                            result.suffix_invocations,
                            count,
                            result.saturation_rate.item() * count,
                            0.0
                            if result.fm_loss is None
                            else result.fm_loss.detach().item() * result.fm_samples,
                            0.0
                            if result.shortcut_loss is None
                            else result.shortcut_loss.detach().item() * result.shortcut_samples,
                        ],
                        dtype=torch.float64,
                        device=target_device,
                    )
                if recipe.distributed == "fsdp1":
                    norm = wrapped.clip_grad_norm_(recipe.max_grad_norm)
                else:
                    norm = torch.nn.utils.clip_grad_norm_(
                        wrapped.parameters(), recipe.max_grad_norm
                    )
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite SnapFlow gradient norm")
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                step += 1
                if weight_ema is not None:
                    weight_ema.update(step)
                local_invocations = int(metrics[4].item())
                if world_size > 1:
                    torch.distributed.all_reduce(metrics)
                values = metrics.cpu().tolist()
                # The CPU read above waits for GPU work. This wall time includes
                # data loading and collective waits, but excludes checkpoint I/O.
                step_seconds = time.perf_counter() - step_started
                run["optimizer_steps"] = step
                run["sample_exposures"] += int(values[5])
                run["suffix_sample_equivalent"] += int(values[3])
                run["suffix_invocations_per_rank"] += local_invocations
                if rank == 0:
                    import json

                    memory_metrics = (
                        {
                            "rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(
                                target_device
                            ),
                            "rank0_peak_reserved_bytes": torch.cuda.max_memory_reserved(
                                target_device
                            ),
                        }
                        if target_device.type == "cuda"
                        else {}
                    )
                    with (run_dir / "metrics.jsonl").open("a") as log:
                        log.write(
                            json.dumps(
                                {
                                    "at_utc8": now(),
                                    "step": step,
                                    "epoch": epoch,
                                    "loss": values[0] / values[5],
                                    "fm_loss": values[7] / values[1] if values[1] else None,
                                    "shortcut_loss": values[8] / values[2] if values[2] else None,
                                    "shortcut_weight": shortcut_weight,
                                    "fm_samples": int(values[1]),
                                    "shortcut_samples": int(values[2]),
                                    "sample_exposures": run["sample_exposures"],
                                    "suffix_sample_equivalent": int(values[3]),
                                    "suffix_invocations_per_rank": local_invocations,
                                    "saturation_rate": values[6] / values[5],
                                    "learning_rate": lr,
                                    "next_learning_rate": float(optimizer.param_groups[0]["lr"]),
                                    "grad_norm": float(norm),
                                    "rank0_batch_indices": indices,
                                    **(
                                        {"data_epoch": dataset.epoch_record}
                                        if hasattr(dataset, "epoch_record")
                                        else {}
                                    ),
                                    "rank0_step_seconds": step_seconds,
                                    "rank0_data_seconds": data_seconds,
                                    "global_samples_per_second": values[5] / step_seconds,
                                    **memory_metrics,
                                },
                                allow_nan=False,
                            )
                            + "\n"
                        )
                if step % recipe.export_every == 0 or step == recipe.steps:
                    state = _full_model_state(wrapped, recipe)
                    if rank == 0:
                        checkpoint = adapter.export(
                            run_dir / f"checkpoint-{step:08d}",
                            source=source,
                            step=step,
                            data_digest=dataset.digest,
                            state_dict=state,
                        )
                        run["checkpoints"].append(
                            {
                                "step": step,
                                "path": checkpoint.name,
                                "manifest_sha256": hash_file(checkpoint / "manifest.json"),
                                "model_sha256": model_digest(
                                    read_json(checkpoint / "manifest.json")
                                ),
                                "weights_sha256": hash_file(checkpoint / "model.safetensors"),
                            }
                        )
                        if weight_ema is not None and weight_ema.last_step is not None:
                            ema_state = weight_ema.overlay(state)
                            ema_checkpoint = adapter.export(
                                run_dir / f"checkpoint-{step:08d}-ema",
                                source=source,
                                step=step,
                                data_digest=dataset.digest,
                                state_dict=ema_state,
                                postprocess=weight_ema.record(),
                            )
                            run["ema_checkpoints"].append(
                                {
                                    "step": step,
                                    "path": ema_checkpoint.name,
                                    "manifest_sha256": hash_file(ema_checkpoint / "manifest.json"),
                                    "model_sha256": model_digest(
                                        read_json(ema_checkpoint / "manifest.json")
                                    ),
                                    "weights_sha256": hash_file(
                                        ema_checkpoint / "model.safetensors"
                                    ),
                                    "postprocess": weight_ema.record(),
                                }
                            )
                            del ema_state
                    del state
                    if world_size > 1:
                        torch.distributed.barrier()
                if rank == 0:
                    write_json(run_dir / "run.json", run)
            epoch += 1
        run.update(status="completed", finished_at_utc8=now())
        if rank == 0:
            write_json(run_dir / "run.json", run)
        return run_dir
    except BaseException as error:
        if rank == 0 and run_dir.exists():
            write_json(
                run_dir / "failure.json",
                {"at_utc8": now(), "error": str(error), "type": type(error).__name__},
            )
        raise
    finally:
        if created_group:
            torch.distributed.destroy_process_group()

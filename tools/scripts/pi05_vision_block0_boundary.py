"""Replay PI0.5 PyTorch SigLIP block 0 with identical JAX encoder input."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from dexinf.models.pi05.building.verify_conversion import verify_conversion

KEYS = ("vision/encoder_input", "vision/block00_attn", "vision/block00_mlp", "vision/block00")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float32(value: np.ndarray) -> np.ndarray:
    if value.dtype.kind == "V" and value.dtype.itemsize == 2:
        return (value.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32)


def _stats(left: np.ndarray, right: np.ndarray) -> dict:
    difference = np.abs(_float32(left).astype(np.float64) - _float32(right).astype(np.float64))
    return {
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
        "unequal": int(np.count_nonzero(difference)),
    }


def run(
    raw: Path,
    converted: Path,
    openpi: Path,
    fixture: Path,
    jax_trace: Path,
    pytorch_trace: Path,
    out: Path,
    *,
    device: str,
    jax_instrumented_trace: Path | None = None,
) -> dict:
    import jax
    import torch
    from openpi.policies import policy_config
    from openpi.training import config as training_config

    conversion = verify_conversion(raw, converted, openpi)
    if not torch.cuda.is_available() or not device.startswith("cuda:"):
        raise ValueError("PI0.5 SigLIP boundary probe requires a named CUDA GPU")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = training_config.get_config("pi05_libero")
    config = dataclasses.replace(
        config, model=dataclasses.replace(config.model, pytorch_compile_mode=None)
    )
    policy = policy_config.create_trained_policy(
        config, converted, sample_kwargs={"num_steps": 10}, pytorch_device=device
    )
    layer = policy._model.paligemma_with_expert.paligemma.vision_tower.vision_model.encoder.layers[
        0
    ]
    traces = {}
    for name, path in (("jax", jax_trace), ("pytorch", pytorch_trace)):
        with np.load(path, allow_pickle=False) as archive:
            if not set(KEYS).issubset(archive.files):
                raise ValueError("PI0.5 vision trace lacks block-0 boundaries")
            traces[name] = {key: archive[key].copy() for key in KEYS}
    if jax_instrumented_trace is not None:
        with np.load(jax_instrumented_trace, allow_pickle=False) as archive:
            for key in (
                "vision/block00_ln1",
                "vision/block00_query",
                "vision/block00_key",
                "vision/block00_value",
            ):
                traces["jax"][key] = archive[key].copy()
    jax_input = traces["jax"]["vision/encoder_input"]
    torch_input = traces["pytorch"]["vision/encoder_input"]
    if (
        jax_input.shape != (1, 256, 1152)
        or torch_input.shape != jax_input.shape
        or jax_input.dtype.kind != "V"
        or jax_input.dtype.itemsize != 2
    ):
        raise ValueError("PI0.5 JAX/PyTorch vision inputs have unexpected shapes or dtypes")

    def replay(value: np.ndarray, *, jax_bits: bool) -> dict:
        if jax_bits:
            data = torch.from_numpy(value.view(np.uint16).copy().view(np.int16))
            tensor = data.view(torch.bfloat16).to(device)
        else:
            tensor = torch.from_numpy(value.copy()).to(device).to(torch.bfloat16)
        recorded = {}
        norm_hook = layer.layer_norm1.register_forward_hook(
            lambda _module, _args, output: recorded.update(ln1=output.detach())
        )
        projection_hooks = []
        for name, module_name in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            projection_hooks.append(
                getattr(layer.self_attn, module_name).register_forward_hook(
                    lambda _module, _args, output, name=name: recorded.update(
                        {name: output.detach()}
                    )
                )
            )
        attn_hook = layer.self_attn.register_forward_hook(
            lambda _module, _args, output: recorded.update(attn=output[0].detach())
        )
        mlp_hook = layer.mlp.register_forward_hook(
            lambda _module, _args, output: recorded.update(mlp=output.detach())
        )
        try:
            with torch.inference_mode():
                block = layer(tensor, attention_mask=None)[0]
        finally:
            norm_hook.remove()
            for hook in projection_hooks:
                hook.remove()
            attn_hook.remove()
            mlp_hook.remove()
        return {
            "vision/encoder_input": tensor.float().cpu().numpy(),
            "vision/block00_ln1": recorded["ln1"].float().cpu().numpy(),
            **{
                f"vision/block00_{name}": recorded[name]
                .reshape(1, 256, 16, 72)
                .float()
                .cpu()
                .numpy()
                for name in ("query", "key", "value")
            },
            "vision/block00_attn": recorded["attn"].float().cpu().numpy(),
            "vision/block00_mlp": recorded["mlp"].float().cpu().numpy(),
            "vision/block00": block.float().cpu().numpy(),
        }

    torch_replay = replay(torch_input, jax_bits=False)
    jax_replay = replay(jax_input, jax_bits=True)
    comparisons = {
        key: {
            "input_torch_replay_vs_saved_torch": _stats(torch_replay[key], traces["pytorch"][key]),
            "jax_input_replay_vs_jax": _stats(jax_replay[key], traces["jax"][key]),
            "jax_input_replay_vs_torch_input_replay": _stats(jax_replay[key], torch_replay[key]),
        }
        for key in KEYS
    }
    if jax_instrumented_trace is not None:
        for key in (
            "vision/block00_ln1",
            "vision/block00_query",
            "vision/block00_key",
            "vision/block00_value",
        ):
            comparisons[key] = {
                "jax_input_replay_vs_jax": _stats(jax_replay[key], traces["jax"][key]),
                "jax_input_replay_vs_torch_input_replay": _stats(
                    jax_replay[key], torch_replay[key]
                ),
            }
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-vision-block0-identical-input-boundary-only",
        "source_model_sha256": conversion["source_model_sha256"],
        "effective_weight_sha256": conversion["inference_weight_identity"][
            "effective_weight_sha256"
        ],
        "fixture_sha256": sha256(fixture),
        "jax_trace_sha256": sha256(jax_trace),
        "jax_instrumented_trace_sha256": (
            sha256(jax_instrumented_trace) if jax_instrumented_trace else None
        ),
        "jax_qkv_captured_inside_scanned_attention": jax_instrumented_trace is not None,
        "pytorch_trace_sha256": sha256(pytorch_trace),
        "script_sha256": sha256(Path(__file__).resolve()),
        "torch_version": torch.__version__,
        "jax_version": jax.__version__,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(device),
        "comparisons": comparisons,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--openpi", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--jax-trace", type=Path, required=True)
    parser.add_argument("--pytorch-trace", type=Path, required=True)
    parser.add_argument("--jax-instrumented-trace", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(
        args.raw,
        args.converted,
        args.openpi,
        args.fixture,
        args.jax_trace,
        args.pytorch_trace,
        args.out,
        device=args.device,
        jax_instrumented_trace=args.jax_instrumented_trace,
    )
    for key, comparison in result["comparisons"].items():
        print(key, {name: value["max_abs"] for name, value in comparison.items()})

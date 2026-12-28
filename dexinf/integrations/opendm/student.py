"""Target-time-aware loading for offline OpenDM vision construction."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch


def is_student_checkpoint(checkpoint: str | Path) -> bool:
    root = Path(checkpoint)
    for name, field, value in (
        ("manifest.json", "variant", "snapflow1"),
        ("config.json", "sampling_mode", "snapflow1"),
    ):
        path = root / name
        if path.is_file() and json.loads(path.read_text()).get(field) == value:
            return True
    return False


def load_student(request: dict):
    """Return the strict, actually restored model and a relocation-stable proof."""
    import torch
    from safetensors import safe_open

    from dexinf.models import resolve_model
    from dexinf.models.dm05.snapflow import DM05DistillationAdapter, TARGET_KEYS

    if request.get("sampling_mode") != "snapflow1" or request.get("diffusion_steps") != 1:
        raise ValueError("Student component construction requires explicit SnapFlow1 / 1 NFE")
    source = resolve_model(request["checkpoint"])
    manifest_path = source.path / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        manifest.get("variant") != "snapflow1"
        or source.definition["sampling"] != {"method": "snapflow1", "steps": 1}
        or manifest["distillation"]["recipe"]["precision_policy"] != "bf16_mixed"
    ):
        raise ValueError("Student component construction requires a BF16 SnapFlow1 model_package")
    if source.definition["chunk_size"] != request["chunk_size"]:
        raise ValueError("Student chunk_size override contradicts the exported model_package")
    if len(source.definition["cameras"]) != request["num_images"]:
        raise ValueError("Student image count contradicts the exported model_package")
    raw_sha = source.identity["files"]["model.safetensors"]["sha256"]
    for key, actual in (
        ("model_sha256", source.identity["model_sha256"]),
        ("source_model_sha256", raw_sha),
    ):
        if request.get(key) != actual:
            raise ValueError(f"Student {key} differs from the resolved build source")
    adapter = DM05DistillationAdapter.load_student(
        source.path, device="cpu", precision_policy="bf16_mixed"
    )
    model = adapter.model.eval()
    loaded = model.state_dict()
    tensors = {}
    with safe_open(str(source.path / "model.safetensors"), framework="pt", device="cpu") as stream:
        for name in sorted(TARGET_KEYS):
            actual, stored = loaded[name].detach().cpu().contiguous(), stream.get_tensor(name)
            payload = actual.view(torch.uint8).numpy().tobytes()
            if (
                actual.dtype != torch.bfloat16
                or stored.dtype != actual.dtype
                or actual.shape != stored.shape
                or payload != stored.contiguous().view(torch.uint8).numpy().tobytes()
            ):
                raise ValueError(f"Student target-time tensor was not restored exactly: {name}")
            tensors[name] = {
                "shape": list(actual.shape),
                "dtype": str(actual.dtype),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
    if manifest_path.read_bytes() != manifest_bytes:
        raise ValueError("Student package manifest changed during model loading")
    return model, {
        "verification": "loaded_student_target_time_weights",
        "model_sha256": source.identity["model_sha256"],
        "source_model_sha256": raw_sha,
        "checkpoint_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sampling": {"method": "snapflow1", "steps": 1},
        "chunk_size": request["chunk_size"],
        "precision_policy": "bf16_mixed",
        "target_time": tensors,
    }


def run_component(operation: str, request: dict) -> dict:
    """Load student weights into the pinned upstream implementation."""
    if operation != "build-vision":
        raise ValueError(f"Unknown student component operation: {operation}")
    module = importlib.import_module("opendm.infer.build_vision_trt")
    model, proof = load_student(request)
    called = False

    def loader(checkpoint, *, config_overrides=None, dtype=None, **kwargs):
        nonlocal called
        import torch

        if Path(checkpoint).resolve() != Path(request["checkpoint"]).resolve():
            raise ValueError("Upstream component attempted to load a different checkpoint")
        if config_overrides not in (None, {"chunk_size": request["chunk_size"]}):
            raise ValueError("Upstream component attempted an unsupported student config override")
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Unexpected upstream student component load precision")
        called = True
        return model.to(dtype=dtype)

    with (
        patch.object(module, "load_dm05_model_for_inference", loader),
        patch.object(sys, "argv", [module.__name__, *request["argv"]]),
    ):
        module.main()
    if not called:
        raise ValueError("Upstream component did not load the verified student")
    return {"student_verification": proof, "operation": operation}

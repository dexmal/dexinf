"""Check that skipping unused prefix outputs preserves every expert KV bit."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from dexinf.artifacts import hash_file as sha256


def _load_stack(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load PI0.5 prefix module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NativePrefixStack


def _run(
    stack_type,
    model: Path,
    libraries: Path,
    device: str,
    inputs: list[tuple[np.ndarray, np.ndarray]],
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    stack = stack_type(model, libraries, device=device, generated_rope=True)
    try:
        return [stack.run(embeddings, mask, None, None) for embeddings, mask in inputs]
    finally:
        stack.close()


def validate(
    model: Path,
    fixture: Path,
    old_source: Path,
    new_source: Path,
    old_native: Path,
    new_native: Path,
    out: Path,
    *,
    device: str,
) -> dict:
    with np.load(fixture, allow_pickle=False) as data:
        embeddings = data["prefix_embeddings"].copy()
        mask = data["prefix_mask"].reshape(-1).astype(np.uint8)
    if (
        embeddings.shape != (1, 968, 2048)
        or embeddings.dtype != np.uint16
        or mask.shape != (968,)
        or np.any(mask > 1)
    ):
        raise ValueError("PI0.5 prefix fixture differs")
    modified = embeddings.copy()
    modified[:, 768:772, :] ^= np.uint16(0x0001)
    modified_mask = mask.copy()
    modified_mask[787] = 0
    inputs = [(embeddings, mask), (modified, modified_mask), (embeddings, mask)]
    old_type = _load_stack(old_source, "pi05_old_prefix_stack")
    new_type = _load_stack(new_source, "pi05_new_prefix_stack")
    with tempfile.TemporaryDirectory(prefix="pi05-prefix-parity-") as name:
        view = Path(name)
        (view / "model.safetensors").symlink_to(
            (model / "weights.safetensors").resolve(strict=True)
        )
        old_outputs = _run(old_type, view, old_native, device, inputs)
        new_outputs = _run(new_type, view, new_native, device, inputs)
    checks = []
    for request_index, (old_layers, new_layers) in enumerate(
        zip(old_outputs, new_outputs, strict=True)
    ):
        if len(old_layers) != 18 or len(new_layers) != 18:
            raise AssertionError("PI0.5 prefix did not return 18 KV layers")
        for layer_index, ((old_key, old_value), (new_key, new_value)) in enumerate(
            zip(old_layers, new_layers, strict=True)
        ):
            key_bad = int(np.count_nonzero(old_key != new_key))
            value_bad = int(np.count_nonzero(old_value != new_value))
            checks.append(
                {
                    "request": request_index,
                    "layer": layer_index,
                    "key_mismatches": key_bad,
                    "value_mismatches": value_bad,
                }
            )
            if key_bad or value_bad:
                raise AssertionError(
                    f"PI0.5 prefix KV differs at request {request_index}, layer {layer_index}"
                )
    for index in (0, 2):
        if any(
            not np.array_equal(a, b)
            for (a, _), (b, _) in zip(new_outputs[index], new_outputs[0], strict=True)
        ):
            raise AssertionError("PI0.5 prefix A→B→A is not repeatable")
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-prefix-unused-output-and-final-layer-skip-parity",
        "model_manifest_sha256": sha256(model / "manifest.json"),
        "fixture_sha256": sha256(fixture),
        "old_source_sha256": sha256(old_source),
        "new_source_sha256": sha256(new_source),
        "old_libraries": {
            name: sha256(old_native / f"libpi05-prefix-{name}.so")
            for name in ("attention-output", "mlp")
        },
        "new_libraries": {
            name: sha256(new_native / f"libpi05-prefix-{name}.so")
            for name in ("attention-output", "mlp")
        },
        "script_sha256": sha256(Path(__file__).resolve()),
        "request_input_sha256": [
            {
                "embeddings": hashlib.sha256(e.tobytes()).hexdigest(),
                "mask": hashlib.sha256(m.tobytes()).hexdigest(),
            }
            for e, m in inputs
        ],
        "checked_requests": len(inputs),
        "checked_layers_per_request": 18,
        "checked_kv_arrays": len(checks) * 2,
        "all_kv_bitwise_equal": True,
        "all_checks": checks,
        "input_b_is_synthetic": True,
        "full_policy_action_claim": False,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "fixture", "old-source", "new-source", "old-native", "new-native", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = validate(
        args.model,
        args.fixture,
        args.old_source,
        args.new_source,
        args.old_native,
        args.new_native,
        args.out,
        device=args.device,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "checked_requests",
                    "checked_layers_per_request",
                    "checked_kv_arrays",
                    "all_kv_bitwise_equal",
                )
            },
            indent=2,
        )
    )

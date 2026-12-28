"""GPU/ML dependencies live in this offline subprocess, never the native server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dexinf.artifacts import write_json

from .source import resolve_source
from .student import load_student, run_component


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular JSON file: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _build_metadata() -> dict:
    import tensorrt
    import torch

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    return {
        "tensorrt": tensorrt.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "gpu_multiprocessors": properties.multi_processor_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("probe", "verify-student", "build-vision"))
    parser.add_argument("--opendm-source", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    resolve_source(args.opendm_source)
    request = _read_json(args.request)
    metadata = _build_metadata()
    expected = request["target_metadata"]
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f"Target {key} mismatch: expected {value!r}, found {metadata.get(key)!r}"
            )
    if args.operation == "probe":
        result = {"build_metadata": metadata}
    elif args.operation == "verify-student":
        _, result = load_student(request)
    else:
        result = run_component(args.operation, request)
    write_json(args.output, result)


if __name__ == "__main__":
    main()

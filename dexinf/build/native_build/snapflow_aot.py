#!/usr/bin/env python3
"""Compile the chunk-50 SnapFlow update without running inference."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime
from dexinf.artifacts import hash_file
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from dexinf.build.native_build.aot import (
    KernelSpec,
    compile_spec,
    pointer_signature,
    validate_compile_target,
)


def spec():
    return KernelSpec(
        "_snapflow_update_kernel",
        "dm05_robotwin_action_snapflow_update",
        ",".join(pointer_signature(5) + ["50", "32", "20.0", "2048"]),
        (1, 1, 1),
        4,
        3,
        "native",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    kernel = spec()
    if args.dry_run:
        print(json.dumps(asdict(kernel), indent=2))
        return
    import triton
    import torch

    capability = list(torch.cuda.get_device_capability())
    compile_target = validate_compile_target(capability)
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("SnapFlow AOT output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    tool_dir = Path(triton.__file__).resolve().parent / "tools"
    source = Path(__file__).resolve().parents[3] / "runtime/kernels/dm05/dm05_native_kernels.py"
    record = compile_spec(
        kernel, output, tool_dir / "compile.py", tool_dir / "link.py", {"native": source}
    )
    manifest = {
        "schema_version": 1,
        "compile_target": compile_target,
        "profile": "dm05-robotwin2-snapflow1",
        "chunk_size": 50,
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "source_sha256": hash_file(source),
        "kernels": [record],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(output / "manifest.json")


if __name__ == "__main__":
    main()

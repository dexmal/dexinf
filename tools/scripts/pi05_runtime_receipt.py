"""Record a PI0.5 reference evaluation's immutable inputs and runtime context."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dexinf.models import get_definition, resolve_model
from dexinf.models.pi05.upstream import (
    verify_lerobot,
    verify_libero,
    verify_tokenizer,
    verify_upstream,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_sha256(root: Path) -> str:
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.relative_to(root).parts
        and path.suffix != ".pyc"
    )
    records = {path.relative_to(root).as_posix(): sha256(path) for path in files}
    return hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def receipt(args: argparse.Namespace) -> dict:
    source = resolve_model(args.checkpoint)
    if source.model_id != "pi05-libero":
        raise ValueError("Receipt requires the pinned pi05-libero checkpoint")
    image = json.loads(
        subprocess.check_output(["docker", "image", "inspect", args.eval_image], text=True)
    )[0]
    packages = ("jax", "jaxlib", "flax", "orbax-checkpoint", "numpy", "sentencepiece")
    return {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "checkpoint_model_sha256": source.identity["model_sha256"],
        "checkpoint_manifest_sha256": sha256(args.checkpoint / "dexinfer-source-manifest.json"),
        "openpi_source_sha256": verify_upstream(args.openpi, get_definition("pi05-libero")),
        "libero_source_sha256": verify_libero(args.openpi / "third_party/libero"),
        "lerobot_python_source_sha256": verify_lerobot(args.lerobot),
        "paligemma_tokenizer_sha256": verify_tokenizer(),
        "libero_config_sha256": sha256(args.libero_config / "config.yaml"),
        "eval_deps_tree_sha256": tree_sha256(args.eval_deps),
        "eval_image": args.eval_image,
        "eval_image_id": image["Id"],
        "python_packages": {name: importlib.metadata.version(name) for name in packages},
        "gpu_inventory": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--openpi", type=Path, required=True)
    parser.add_argument("--lerobot", type=Path, required=True)
    parser.add_argument("--libero-config", type=Path, required=True)
    parser.add_argument("--eval-deps", type=Path, required=True)
    parser.add_argument("--eval-image", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = receipt(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(args.out)

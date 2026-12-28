"""Repack a validated PI0.5 candidate with replacement native libraries.

Unchanged files are hardlinked to the immutable input bundle to avoid another
large model copy on a space-constrained evaluation host. This is a local
diagnostic materialization; use the ordinary bundle builder for distribution.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from dexinf.artifacts import canonical_digest, file_record, utc8_now
from dexinf.models.pi05.candidate_bundle import (
    NATIVE_BUILD_MANIFEST,
    NATIVE_FILES,
    verify_candidate_bundle,
)
from dexinf.artifacts import hash_file as sha256


def repack(base: Path, native: Path, out: Path) -> dict:
    base, native, out = map(Path, (base, native, out))
    source = verify_candidate_bundle(base)
    if out.exists():
        raise FileExistsError(f"PI0.5 output already exists: {out}")
    if not native.is_dir() or any(not (native / name).is_file() for name in NATIVE_FILES):
        raise ValueError("PI0.5 replacement native library inventory incomplete")
    provenance = native / NATIVE_BUILD_MANIFEST
    provenance_key = f"native/{NATIVE_BUILD_MANIFEST}"
    if provenance_key in source["files"] and not provenance.is_file():
        raise ValueError("PI0.5 replacement native build provenance missing")
    out.parent.mkdir(parents=True, exist_ok=True)
    if base.stat().st_dev != out.parent.stat().st_dev:
        raise ValueError("PI0.5 diagnostic hardlinks require one filesystem")
    with tempfile.TemporaryDirectory(prefix=".pi05-repack-", dir=out.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        component_names = set(source["files"])
        if provenance.is_file():
            component_names.add(provenance_key)
        for relative in sorted(component_names):
            recorded = source["files"].get(relative)
            original = base / relative
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            replacement = native / target.name if relative.startswith("native/") else original
            if replacement == original or (
                recorded is not None
                and original.is_file()
                and sha256(replacement) == recorded["sha256"]
            ):
                os.link(original, target)
            else:
                shutil.copyfile(replacement, target)
        records = {relative: file_record(stage / relative) for relative in sorted(component_names)}
        variant = source.get("model_variant", "base")
        manifest = {
            **{
                key: source[key]
                for key in (
                    "schema_version",
                    "format",
                    "runnable",
                    "validated_quality",
                    "model_id",
                    "source_model_sha256",
                    "effective_weight_sha256",
                )
            },
            "model_variant": variant,
            **(
                {
                    key: source[key]
                    for key in (
                        "sampling",
                        "checkpoint_manifest",
                        "checkpoint_manifest_record",
                        "source_weights_record",
                        "frozen_prefix_proof",
                        "target_time",
                        "dtype_counts",
                    )
                }
                if variant == "snapflow1"
                else {}
            ),
            "created_at_utc8": utc8_now(),
            "files": records,
            "content_sha256": canonical_digest(records),
            "native_build_manifest_sha256": records.get(provenance_key, {}).get("sha256"),
            "diagnostic_hardlink_base_sha256": source["content_sha256"],
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        verify_candidate_bundle(stage)
        os.rename(stage, out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "native", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = repack(args.base, args.native, args.out)
    print(json.dumps({"content_sha256": result["content_sha256"], "out": str(args.out)}, indent=2))

"""Extract the frozen PI0.5 SnapFlow export for the mixed-dtype native loader."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
import re
from pathlib import Path

from dexinf.artifacts import ArtifactError, canonical_digest
from dexinf.models.pi05.building.inference_weights import (
    CONTENTS,
    PALIGEMMA_HEAD,
    PALIGEMMA_EMBED,
    UNUSED_EXPERT_HEAD,
    file_record,
    PINNED_STUDENT_EFFECTIVE_SHA256,
    PINNED_STUDENT_INFERENCE_WEIGHTS_SHA256,
    PINNED_STUDENT_INFERENCE_WEIGHTS_SIZE,
    PINNED_STUDENT_PREFIX_EXPANSIONS_SHA256,
    PINNED_STUDENT_PREFIX_INVENTORY_SHA256,
    PINNED_STUDENT_CHECKPOINT_MANIFEST,
    PINNED_STUDENT_CHECKPOINT_CANONICAL_SHA256,
)

TARGET = {
    "target_time_mlp.in_proj.weight": ("F32", [1024, 1024]),
    "target_time_mlp.in_proj.bias": ("F32", [1024]),
    "target_time_mlp.out_proj.weight": ("F32", [1024, 1024]),
    "target_time_mlp.out_proj.bias": ("F32", [1024]),
}
PREFIX = "paligemma_with_expert.paligemma."
EXPECTED_WEIGHTS = "65a8865299389925c1af21924c6b1aa48911ac9f3a006994825c696fba21330b"
PREFIX_FP32_EXPANSIONS = re.compile(
    r"^paligemma_with_expert\.paligemma\.model\."
    r"(?:language_model\.(?:layers\.\d+\.(?:input|post_attention)_layernorm|norm)\.weight|"
    r"vision_tower\.vision_model\.embeddings\.(?:patch_embedding\.(?:weight|bias)|position_embedding\.weight))$"
)


def _header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if not 2 <= length <= 16 * 1024 * 1024:
            raise ArtifactError("Invalid PI0.5 safetensors header")
        return length, json.loads(stream.read(length))


def _tensor_hash(path: Path, header_len: int, descriptor: dict) -> str:
    digest = hashlib.sha256()
    start, end = descriptor["data_offsets"]
    with path.open("rb") as stream:
        stream.seek(8 + header_len + start)
        remaining = end - start
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise ArtifactError("Truncated PI0.5 tensor")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _expanded_bf16_hash(path: Path, header_len: int, descriptor: dict) -> str:
    """Hash the exact FP32 values produced by zero-extending BF16 mantissas."""
    digest = hashlib.sha256()
    start, end = descriptor["data_offsets"]
    if (end - start) % 2:
        raise ArtifactError("Invalid PI0.5 BF16 prefix tensor length")
    with path.open("rb") as stream:
        stream.seek(8 + header_len + start)
        remaining = end - start
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block or len(block) % 2:
                raise ArtifactError("Truncated PI0.5 BF16 prefix tensor")
            expanded = bytearray(len(block) * 2)
            for offset in range(0, len(block), 2):
                expanded[offset * 2 + 2 : offset * 2 + 4] = block[offset : offset + 2]
            digest.update(expanded)
            remaining -= len(block)
    return digest.hexdigest()


def _prefix_proof(student: Path, base: Path, base_manifest: dict) -> dict:
    slen, sh = _header(student)
    blen, bh = _header(base)
    names = sorted(name for name in sh if name.startswith(PREFIX))
    if not names or names != sorted(name for name in bh if name.startswith(PREFIX)):
        raise ArtifactError("PI0.5 frozen prefix tensor inventory differs")
    records, expanded = [], []
    for name in names:
        left, right = sh[name], bh[name]
        if left["shape"] != right["shape"]:
            raise ArtifactError(f"PI0.5 frozen prefix descriptor differs: {name}")
        sd = _tensor_hash(student, slen, left)
        if left["dtype"] == right["dtype"]:
            bd = _tensor_hash(base, blen, right)
            comparison = "identical_bytes"
        elif (left["dtype"], right["dtype"]) == (
            "F32",
            "BF16",
        ) and PREFIX_FP32_EXPANSIONS.fullmatch(name):
            bd = _expanded_bf16_hash(base, blen, right)
            comparison = "exact_bf16_to_fp32_expansion"
            expanded.append(name)
        else:
            raise ArtifactError(f"PI0.5 frozen prefix dtype differs: {name}")
        if sd != bd:
            raise ArtifactError(f"PI0.5 frozen prefix bytes differ: {name}")
        records.append(
            {
                "name": name,
                "student_dtype": left["dtype"],
                "base_dtype": right["dtype"],
                "shape": left["shape"],
                "comparison": comparison,
                "semantic_sha256": sd,
            }
        )
    if len(expanded) != 40:
        raise ArtifactError("PI0.5 frozen prefix FP32 expansion inventory differs")
    return {
        "schema_version": 1,
        "scope": "pi05-snapflow-frozen-prefix-full-tensor-identity",
        "tensor_count": len(records),
        "tensor_inventory_sha256": canonical_digest(records),
        "tensors": records,
        "exact_byte_tensor_count": len(records) - len(expanded),
        "exact_bf16_to_fp32_tensor_count": len(expanded),
        "exact_bf16_to_fp32_names_sha256": canonical_digest(expanded),
        "base_weights_sha256": file_record(base)["sha256"],
        "base_effective_weight_sha256": base_manifest["effective_weight_sha256"],
    }


def _repack(source: Path, target: Path) -> dict:
    source_len, header = _header(source)
    metadata = header.get("__metadata__")
    if metadata != {PALIGEMMA_EMBED: PALIGEMMA_HEAD} or UNUSED_EXPERT_HEAD not in header:
        raise ArtifactError("PI0.5 student tied/unused head contract differs")
    tensors = {
        name: value
        for name, value in header.items()
        if name not in {"__metadata__", UNUSED_EXPERT_HEAD}
    }
    if len(tensors) != 815 or any(name not in tensors for name in TARGET):
        raise ArtifactError("PI0.5 student inference tensor inventory differs")
    dtype_counts: dict[str, int] = {}
    target_records = {}
    for name, descriptor in tensors.items():
        dtype_counts[descriptor["dtype"]] = dtype_counts.get(descriptor["dtype"], 0) + 1
        if name in TARGET:
            if (descriptor["dtype"], descriptor["shape"]) != TARGET[name]:
                raise ArtifactError(f"PI0.5 target-time tensor differs: {name}")
            digest = _tensor_hash(source, source_len, descriptor)
            start, end = descriptor["data_offsets"]
            with source.open("rb") as stream:
                stream.seek(8 + source_len + start)
                remaining, nonzero = end - start, False
                while remaining:
                    block = stream.read(min(8 * 1024 * 1024, remaining))
                    if not block:
                        raise ArtifactError("Truncated PI0.5 target-time tensor")
                    nonzero = nonzero or any(block)
                    remaining -= len(block)
            if not nonzero:
                raise ArtifactError(f"PI0.5 trained target-time tensor is zero: {name}")
            target_records[name] = {
                "dtype": descriptor["dtype"],
                "shape": descriptor["shape"],
                "sha256": digest,
            }
    if dtype_counts != {"BF16": 689, "F32": 126}:
        raise ArtifactError("PI0.5 student mixed-dtype inventory differs")
    ordered = sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0])
    rewritten = {"__metadata__": metadata}
    offset = 0
    for name, descriptor in ordered:
        start, end = descriptor["data_offsets"]
        rewritten[name] = {**descriptor, "data_offsets": [offset, offset + end - start]}
        offset += end - start
    header_bytes = json.dumps(rewritten, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    with source.open("rb") as reader, target.open("xb") as writer:
        writer.write(struct.pack("<Q", len(header_bytes)))
        writer.write(header_bytes)
        for _, descriptor in ordered:
            start, end = descriptor["data_offsets"]
            reader.seek(8 + source_len + start)
            remaining = end - start
            while remaining:
                block = reader.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise ArtifactError("Truncated PI0.5 student tensor")
                writer.write(block)
                remaining -= len(block)
        writer.flush()
        os.fsync(writer.fileno())
    return {
        "tensor_count": 815,
        "dtype_counts": dtype_counts,
        "target_time": target_records,
        "tied_embedding_alias": metadata,
        "excluded_tensor": UNUSED_EXPERT_HEAD,
    }


def extract(checkpoint: Path, base_candidate: Path, out: Path) -> dict:
    from dexinf.models.pi05.building.inference_weights import verify_candidate

    checkpoint, base_candidate, out = map(
        lambda p: Path(p).resolve(), (checkpoint, base_candidate, out)
    )
    if out.exists():
        raise ArtifactError(f"PI0.5 output already exists: {out}")
    base = verify_candidate(base_candidate)
    manifest_path, weights = checkpoint / "manifest.json", checkpoint / "model.safetensors"
    source = json.loads(manifest_path.read_text())
    conversion = source.get("source_conversion", {})
    if (
        file_record(manifest_path) != PINNED_STUDENT_CHECKPOINT_MANIFEST
        or canonical_digest(source) != PINNED_STUDENT_CHECKPOINT_CANONICAL_SHA256
        or source.get("schema_version") != 1
        or source.get("family") != "pi05"
        or source.get("kind") != "snapflow_student"
        or source.get("sampling") != "snapflow1"
        or source.get("optimizer_step") != 30000
        or source.get("weights_sha256") != EXPECTED_WEIGHTS
        or file_record(weights)["sha256"] != EXPECTED_WEIGHTS
        or source.get("definition", {}).get("internal_action_dim") != 32
        or source.get("definition", {}).get("chunk_size") != 10
        or source.get("recipe", {}).get("velocity_clip") != 20.0
        or conversion.get("source_model_sha256") != base["source_model_sha256"]
        or conversion.get("upstream_commit") != base["upstream_commit"]
        or conversion.get("inference_weight_identity", {}).get("effective_weight_sha256")
        != base["effective_weight_sha256"]
    ):
        raise ArtifactError("PI0.5 trained export contract differs")
    proof = _prefix_proof(weights, base_candidate / "weights.safetensors", base)
    if (
        proof["tensor_inventory_sha256"] != PINNED_STUDENT_PREFIX_INVENTORY_SHA256
        or proof["exact_bf16_to_fp32_names_sha256"] != PINNED_STUDENT_PREFIX_EXPANSIONS_SHA256
    ):
        raise ArtifactError("PI0.5 frozen prefix proof identity differs")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-student-", dir=out.parent) as tmp:
        root = Path(tmp)
        details = _repack(weights, root / "weights.safetensors")
        if file_record(root / "weights.safetensors") != {
            "sha256": PINNED_STUDENT_INFERENCE_WEIGHTS_SHA256,
            "size_bytes": PINNED_STUDENT_INFERENCE_WEIGHTS_SIZE,
        }:
            raise ArtifactError("PI0.5 deterministic student repack identity differs")
        # The export adds one trailing newline after the frozen conversion
        # config. Restore the exact converted bytes bound by source_conversion.
        config_bytes = (checkpoint / "config.json").read_bytes()
        if not config_bytes.endswith(b"\n"):
            raise ArtifactError("PI0.5 student config wrapper differs")
        (root / "config.json").write_bytes(config_bytes[:-1])
        shutil.copyfile(
            checkpoint / "assets/physical-intelligence/libero/norm_stats.json",
            root / "norm_stats.json",
        )
        shutil.copyfile(
            base_candidate / "paligemma_tokenizer.model", root / "paligemma_tokenizer.model"
        )
        records = {name: file_record(root / name) for name in CONTENTS}
        if (
            records["config.json"] != source["source_conversion"]["converted_config"]
            or records["norm_stats.json"] != source["source_conversion"]["norm_stats"]
            or records["paligemma_tokenizer.model"] != base["files"]["paligemma_tokenizer.model"]
        ):
            raise ArtifactError("PI0.5 student config/norm/tokenizer differs")
        result = {
            "schema_version": 1,
            "format": "pi05-inference-weights-candidate",
            "runnable": False,
            "model_id": "pi05-libero",
            "model_variant": "snapflow1",
            "source_model_sha256": conversion["source_model_sha256"],
            "upstream_commit": conversion["upstream_commit"],
            "effective_weight_sha256": PINNED_STUDENT_EFFECTIVE_SHA256,
            "sampling": {
                "schema_version": 1,
                "mode": "snapflow1",
                "diffusion_steps": 1,
                "current_time": 1.0,
                "target_time": 0.0,
                "velocity_clip": 20.0,
                "internal_action_dim": 32,
                "update": "fp32_clamp_then_subtract",
            },
            "checkpoint_manifest": source,
            "checkpoint_manifest_record": file_record(manifest_path),
            "source_weights_record": file_record(weights),
            "frozen_prefix_proof": proof,
            **details,
            "files": records,
        }
        (root / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        verify_candidate(root)
        os.rename(root, out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(extract(**vars(parser.parse_args())), sort_keys=True))

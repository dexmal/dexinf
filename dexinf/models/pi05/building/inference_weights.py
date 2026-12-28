"""Extract verified PI0.5 inference weights without the unused expert head.

The output is a weight candidate, not a runnable dexinf bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dexinf.artifacts import ArtifactError, canonical_digest
from dexinf.models import get_definition
from dexinf.models.pi05.source import _load_pinned
from dexinf.models.pi05.upstream import PALIGEMMA_TOKENIZER_SHA256
from dexinf.models.pi05.building.effective_identity import UNUSED_EXPERT_HEAD, effective_identity
from dexinf.models.pi05.building.conversion import (
    PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256,
    file_record,
)
from dexinf.models.pi05.building.verify_conversion import verify_conversion

CHUNK_BYTES = 8 * 1024 * 1024
PALIGEMMA_HEAD = "paligemma_with_expert.paligemma.lm_head.weight"
PALIGEMMA_EMBED = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
PINNED_SOURCE_SHA256 = "637f3faa3a8104bcf9cbfea987d81291adfb842af143abb7431cff6aab667fb9"
PINNED_STUDENT_SOURCE_WEIGHTS_SHA256 = (
    "65a8865299389925c1af21924c6b1aa48911ac9f3a006994825c696fba21330b"
)
PINNED_STUDENT_CHECKPOINT_MANIFEST = {
    "sha256": "a113e2a4e18038e6d272f822fc5919bdbdcab74921542c64ff41749c0b2ed297",
    "size_bytes": 5245,
}
PINNED_STUDENT_CHECKPOINT_CANONICAL_SHA256 = (
    "c73df03cc822bcf1154a5b8a19e8df15e6871281fe59b5a20d149c3f03eb540f"
)
PINNED_STUDENT_INFERENCE_WEIGHTS_SHA256 = (
    "9d100ea3d4908d8bb476a5665f7570ffac5ffd28b42d350b7ca7406650312462"
)
PINNED_STUDENT_INFERENCE_WEIGHTS_SIZE = 6_954_841_040
PINNED_STUDENT_EFFECTIVE_SHA256 = "cc27a850c986c3dfbb26864fee70f87334181f80bae8368629bc3ade67d98699"
PINNED_STUDENT_PREFIX_INVENTORY_SHA256 = (
    "07ea9aefef0d80e45c8573c577b93e492a406dc1ae33c42590a678b94809e2f0"
)
PINNED_STUDENT_PREFIX_EXPANSIONS_SHA256 = (
    "ac51002394c0b1d884ab5dcbfefa8bc04314cd3479802f24cd9b70e57a2cc318"
)
PINNED_BASE_INFERENCE_WEIGHTS_SHA256 = (
    "edbff781e4e9a2cdbac3298b50edefe091531840be228fdb1f8672aed29dd029"
)
CONTENTS = ("weights.safetensors", "config.json", "norm_stats.json", "paligemma_tokenizer.model")


def repack(source: Path, target: Path) -> dict:
    """Stream BF16 tensors to a new safetensors file, dropping one known head."""
    with source.open("rb") as reader:
        source_header_length = struct.unpack("<Q", reader.read(8))[0]
        if not 2 <= source_header_length <= 16 * 1024 * 1024:
            raise ArtifactError("Invalid PI0.5 source safetensors header")
        header = json.loads(reader.read(source_header_length))
        metadata = header.get("__metadata__")
        if (
            metadata != {PALIGEMMA_EMBED: PALIGEMMA_HEAD}
            or PALIGEMMA_HEAD not in header
            or UNUSED_EXPERT_HEAD not in header
            or PALIGEMMA_EMBED in header
        ):
            raise ArtifactError("PI0.5 tied PaliGemma embedding or unused head changed")
        tensors = {
            name: descriptor
            for name, descriptor in header.items()
            if name != "__metadata__" and name != UNUSED_EXPERT_HEAD
        }
        if len(tensors) != 811:
            raise ArtifactError("PI0.5 inference tensor inventory changed")
        ordered = sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0])
        rewritten = {"__metadata__": metadata}
        offset = 0
        for name, descriptor in ordered:
            start, end = descriptor["data_offsets"]
            if not isinstance(start, int) or not isinstance(end, int) or end <= start:
                raise ArtifactError("Invalid PI0.5 tensor offsets")
            rewritten[name] = {**descriptor, "data_offsets": [offset, offset + end - start]}
            offset += end - start
        header_bytes = json.dumps(rewritten, separators=(",", ":")).encode()
        header_bytes += b" " * (-len(header_bytes) % 8)
        with target.open("xb") as writer:
            writer.write(struct.pack("<Q", len(header_bytes)))
            writer.write(header_bytes)
            for _, descriptor in ordered:
                start, end = descriptor["data_offsets"]
                reader.seek(8 + source_header_length + start)
                remaining = end - start
                while remaining:
                    block = reader.read(min(CHUNK_BYTES, remaining))
                    if not block:
                        raise ArtifactError("Truncated PI0.5 source tensor")
                    writer.write(block)
                    remaining -= len(block)
            writer.flush()
            os.fsync(writer.fileno())
    return {
        "tensor_count": len(tensors),
        "tied_embedding_alias": metadata,
        "excluded_tensor": UNUSED_EXPERT_HEAD,
    }


def verify_candidate(root: Path) -> dict:
    """Recheck a portable candidate before any native weight loader uses it."""
    if not root.is_dir() or root.is_symlink():
        raise ArtifactError("PI0.5 weight candidate must be a regular directory")
    observed = {item.name for item in root.iterdir()}
    if observed != {*CONTENTS, "manifest.json"}:
        raise ArtifactError("PI0.5 weight candidate file inventory changed")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ArtifactError("PI0.5 weight candidate manifest must be a regular file")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model_variant") == "snapflow1":
        return _verify_student_candidate(root, manifest)
    definition = get_definition("pi05-libero")
    inventory = _load_pinned(definition)
    norm = next(
        item
        for item in inventory["objects"]
        if item["path"] == "assets/physical-intelligence/libero/norm_stats.json"
    )
    if (
        manifest.get("schema_version") != 1
        or manifest.get("format") != "pi05-inference-weights-candidate"
        or manifest.get("runnable") is not False
        or manifest.get("model_id") != "pi05-libero"
        or manifest.get("source_model_sha256") != PINNED_SOURCE_SHA256
        or manifest.get("upstream_commit") != definition["upstream_commit"]
        or manifest.get("effective_weight_sha256") != PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256
        or manifest.get("tensor_count") != 811
        or manifest.get("excluded_tensor") != UNUSED_EXPERT_HEAD
        or manifest.get("tied_embedding_alias") != {PALIGEMMA_EMBED: PALIGEMMA_HEAD}
        or set(manifest.get("files", {})) != set(CONTENTS)
    ):
        raise ArtifactError("PI0.5 candidate provenance or contract changed")
    records = {name: file_record(root / name) for name in CONTENTS}
    if (
        records != manifest["files"]
        or records["norm_stats.json"]
        != {"sha256": norm["sha256"], "size_bytes": norm["size_bytes"]}
        or records["paligemma_tokenizer.model"]["sha256"] != PALIGEMMA_TOKENIZER_SHA256
    ):
        raise ArtifactError("PI0.5 candidate file bytes changed")
    config = json.loads((root / "config.json").read_text())
    if config != {
        "action_dim": 32,
        "action_horizon": 10,
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "precision": "bfloat16",
    }:
        raise ArtifactError("PI0.5 candidate model config changed")
    identity = effective_identity(root / "weights.safetensors", require_excluded_head=False)
    if (
        identity["inference_tensor_count"] != 811
        or identity["excluded_tensor"] is not None
        or identity["effective_weight_sha256"] != PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256
    ):
        raise ArtifactError("PI0.5 candidate inference tensor bytes changed")
    with (root / "weights.safetensors").open("rb") as stream:
        header_length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_length))
    if (
        header.get("__metadata__") != manifest["tied_embedding_alias"]
        or PALIGEMMA_HEAD not in header
        or PALIGEMMA_EMBED in header
    ):
        raise ArtifactError("PI0.5 tied embedding metadata changed")
    return manifest


def _verify_student_candidate(root: Path, manifest: dict) -> dict:
    """Recheck the strict mixed-dtype student extraction without importing Torch."""
    expected_sampling = {
        "schema_version": 1,
        "mode": "snapflow1",
        "diffusion_steps": 1,
        "current_time": 1.0,
        "target_time": 0.0,
        "velocity_clip": 20.0,
        "internal_action_dim": 32,
        "update": "fp32_clamp_then_subtract",
    }
    checkpoint = manifest.get("checkpoint_manifest", {})
    proof = manifest.get("frozen_prefix_proof", {})
    proof_tensors = proof.get("tensors", [])
    if (
        manifest.get("schema_version") != 1
        or manifest.get("format") != "pi05-inference-weights-candidate"
        or manifest.get("runnable") is not False
        or manifest.get("model_id") != "pi05-libero"
        or manifest.get("sampling") != expected_sampling
        or manifest.get("tensor_count") != 815
        or manifest.get("dtype_counts") != {"BF16": 689, "F32": 126}
        or manifest.get("effective_weight_sha256") != PINNED_STUDENT_EFFECTIVE_SHA256
        or manifest.get("excluded_tensor") != UNUSED_EXPERT_HEAD
        or manifest.get("tied_embedding_alias") != {PALIGEMMA_EMBED: PALIGEMMA_HEAD}
        or set(manifest.get("files", {})) != set(CONTENTS)
        or checkpoint.get("schema_version") != 1
        or checkpoint.get("kind") != "snapflow_student"
        or checkpoint.get("sampling") != "snapflow1"
        or checkpoint.get("optimizer_step") != 30000
        or checkpoint.get("recipe", {}).get("velocity_clip") != 20.0
        or checkpoint.get("definition", {}).get("internal_action_dim") != 32
        or checkpoint.get("definition", {}).get("chunk_size") != 10
        or manifest.get("source_model_sha256") != PINNED_SOURCE_SHA256
        or checkpoint.get("weights_sha256")
        != manifest.get("source_weights_record", {}).get("sha256")
        or checkpoint.get("weights_sha256") != PINNED_STUDENT_SOURCE_WEIGHTS_SHA256
        or manifest.get("checkpoint_manifest_record") != PINNED_STUDENT_CHECKPOINT_MANIFEST
        or canonical_digest(checkpoint) != PINNED_STUDENT_CHECKPOINT_CANONICAL_SHA256
        or proof.get("schema_version") != 1
        or proof.get("scope") != "pi05-snapflow-frozen-prefix-full-tensor-identity"
        or proof.get("tensor_count") != 603
        or not isinstance(proof_tensors, list)
        or len(proof_tensors) != 603
        or proof.get("tensor_inventory_sha256") != PINNED_STUDENT_PREFIX_INVENTORY_SHA256
        or proof.get("tensor_inventory_sha256") != canonical_digest(proof_tensors)
        or proof.get("exact_byte_tensor_count") != 563
        or proof.get("exact_bf16_to_fp32_tensor_count") != 40
        or not re.fullmatch(r"[0-9a-f]{64}", str(proof.get("tensor_inventory_sha256", "")))
        or not re.fullmatch(r"[0-9a-f]{64}", str(proof.get("exact_bf16_to_fp32_names_sha256", "")))
        or proof.get("exact_bf16_to_fp32_names_sha256") != PINNED_STUDENT_PREFIX_EXPANSIONS_SHA256
        or proof.get("base_weights_sha256") != PINNED_BASE_INFERENCE_WEIGHTS_SHA256
        or proof.get("base_effective_weight_sha256") != PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256
    ):
        raise ArtifactError("PI0.5 student candidate provenance or contract changed")
    names = set()
    exact, expanded = 0, 0
    for item in proof_tensors:
        if (
            not isinstance(item, dict)
            or set(item)
            != {"name", "student_dtype", "base_dtype", "shape", "comparison", "semantic_sha256"}
            or not isinstance(item["name"], str)
            or not item["name"].startswith("paligemma_with_expert.paligemma.")
            or item["name"] in names
            or not isinstance(item["shape"], list)
            or not item["shape"]
            or not re.fullmatch(r"[0-9a-f]{64}", str(item["semantic_sha256"]))
        ):
            raise ArtifactError("PI0.5 frozen prefix tensor proof differs")
        names.add(item["name"])
        if (
            item["comparison"] == "identical_bytes"
            and item["student_dtype"] == item["base_dtype"]
            and item["student_dtype"] in {"BF16", "F32"}
        ):
            exact += 1
        elif (
            item["comparison"] == "exact_bf16_to_fp32_expansion"
            and item["student_dtype"] == "F32"
            and item["base_dtype"] == "BF16"
        ):
            expanded += 1
        else:
            raise ArtifactError("PI0.5 frozen prefix comparison differs")
    if (exact, expanded) != (563, 40):
        raise ArtifactError("PI0.5 frozen prefix comparison counts differ")
    records = {name: file_record(root / name) for name in CONTENTS}
    if (
        records != manifest["files"]
        or records["weights.safetensors"]
        != {
            "sha256": PINNED_STUDENT_INFERENCE_WEIGHTS_SHA256,
            "size_bytes": PINNED_STUDENT_INFERENCE_WEIGHTS_SIZE,
        }
        or records["config.json"]
        != {
            "sha256": "5c2728c53f4b33ee16380140f303713fdb5df78a8d26ee1489ace374fc54327a",
            "size_bytes": 149,
        }
        or records["norm_stats.json"]
        != {
            "sha256": "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84",
            "size_bytes": 1914,
        }
        or records["paligemma_tokenizer.model"]["sha256"] != PALIGEMMA_TOKENIZER_SHA256
    ):
        raise ArtifactError("PI0.5 student candidate file bytes changed")
    if json.loads((root / "config.json").read_text()) != {
        "action_dim": 32,
        "action_horizon": 10,
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "precision": "bfloat16",
    }:
        raise ArtifactError("PI0.5 student model config changed")
    with (root / "weights.safetensors").open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))
    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    target = {
        "target_time_mlp.in_proj.weight": ("F32", [1024, 1024]),
        "target_time_mlp.in_proj.bias": ("F32", [1024]),
        "target_time_mlp.out_proj.weight": ("F32", [1024, 1024]),
        "target_time_mlp.out_proj.bias": ("F32", [1024]),
    }
    counts = {
        kind: sum(value.get("dtype") == kind for value in tensors.values())
        for kind in ("BF16", "F32")
    }
    if (
        len(tensors) != 815
        or counts != manifest["dtype_counts"]
        or header.get("__metadata__") != manifest["tied_embedding_alias"]
        or UNUSED_EXPERT_HEAD in tensors
        or any(
            name not in tensors
            or (tensors[name].get("dtype"), tensors[name].get("shape")) != descriptor
            for name, descriptor in target.items()
        )
        or set(manifest.get("target_time", {})) != set(target)
    ):
        raise ArtifactError("PI0.5 student tensor inventory changed")
    for name, (dtype, shape) in target.items():
        descriptor = tensors[name]
        start, end = descriptor["data_offsets"]
        with (root / "weights.safetensors").open("rb") as stream:
            stream.seek(8 + length + start)
            payload = stream.read(end - start)
        expected = {"dtype": dtype, "shape": shape, "sha256": hashlib.sha256(payload).hexdigest()}
        if (
            len(payload) != end - start
            or not any(payload)
            or manifest["target_time"][name] != expected
        ):
            raise ArtifactError(f"PI0.5 target-time tensor bytes differ: {name}")
    return manifest


def extract(raw: Path, converted: Path, openpi: Path, out: Path) -> dict:
    from openpi.shared import download

    if out.exists():
        raise ArtifactError(f"PI0.5 output already exists: {out}")
    conversion = verify_conversion(raw, converted, openpi)
    reference_identity = conversion["inference_weight_identity"]
    tokenizer = Path(
        download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
    )
    if file_record(tokenizer)["sha256"] != PALIGEMMA_TOKENIZER_SHA256:
        raise ArtifactError("PI0.5 tokenizer differs from pinned reference")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-weights-", dir=out.parent) as staging:
        root = Path(staging)
        extraction = repack(converted / "model.safetensors", root / "weights.safetensors")
        result_identity = effective_identity(
            root / "weights.safetensors", require_excluded_head=False
        )
        if (
            result_identity["inference_tensor_count"] != 811
            or result_identity["excluded_tensor"] is not None
            or result_identity["effective_weight_sha256"]
            != reference_identity["effective_weight_sha256"]
        ):
            raise ArtifactError("Extracted PI0.5 weights differ from official conversion")
        shutil.copyfile(converted / "config.json", root / "config.json")
        shutil.copyfile(
            converted / "assets/physical-intelligence/libero/norm_stats.json",
            root / "norm_stats.json",
        )
        shutil.copyfile(tokenizer, root / "paligemma_tokenizer.model")
        files = {name: file_record(root / name) for name in CONTENTS}
        if (
            files["config.json"] != conversion["converted_config"]
            or files["norm_stats.json"] != conversion["norm_stats"]
            or files["paligemma_tokenizer.model"]["sha256"] != PALIGEMMA_TOKENIZER_SHA256
        ):
            raise ArtifactError("PI0.5 config, normalization or tokenizer identity changed")
        manifest = {
            "schema_version": 1,
            "format": "pi05-inference-weights-candidate",
            "runnable": False,
            "created_at_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "model_id": "pi05-libero",
            "source_model_sha256": conversion["source_model_sha256"],
            "upstream_commit": conversion["upstream_commit"],
            "converted_weight": conversion["converted_weight"],
            "effective_weight_sha256": result_identity["effective_weight_sha256"],
            **extraction,
            "files": files,
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(root, out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--openpi", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = extract(args.raw, args.converted, args.openpi, args.out)
    print(
        json.dumps(
            {
                "output": str(args.out),
                "effective_weight_sha256": result["effective_weight_sha256"],
                "tensor_count": result["tensor_count"],
                "runnable": result["runnable"],
            }
        )
    )

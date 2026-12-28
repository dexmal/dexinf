"""Hash PI0.5 inference weights independent of an unused random output head.

The pinned official converter saves Gemma expert's randomly initialized
``lm_head`` even though PI0.5 inference calls ``gemma_expert.model.forward``
and never evaluates that head. Its bytes can differ across equivalent exports.
This digest includes every other tensor's name, dtype, shape and bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

UNUSED_EXPERT_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"
# This byte string is an artifact-format domain separator, not a product name.
# Existing PI0.5 manifests and the audited pinned digest were created with it;
# changing it would re-identify unchanged tensor bytes and invalidate releases.
DOMAIN = b"dexinfer-pi05-effective-weights-v1\0"
MAX_HEADER_BYTES = 16 * 1024 * 1024


def _stream_digest(handle, offset: int, length: int, digest) -> None:
    handle.seek(offset)
    left = length
    while left:
        block = handle.read(min(left, 8 * 1024 * 1024))
        if not block:
            raise ValueError("Truncated PI0.5 safetensors data")
        digest.update(block)
        left -= len(block)


def _hash_tensors(handle, tensors: dict, data_start: int, excluded_key: str) -> tuple[str, str]:
    effective = hashlib.sha256(DOMAIN)
    excluded = hashlib.sha256()
    for key in sorted(tensors):
        descriptor = tensors[key]
        start, end = descriptor["data_offsets"]
        if key == excluded_key:
            _stream_digest(handle, data_start + start, end - start, excluded)
            continue
        item = {
            "name": key,
            "dtype": descriptor["dtype"],
            "shape": descriptor["shape"],
            "nbytes": end - start,
        }
        label = json.dumps(item, sort_keys=True, separators=(",", ":")).encode()
        effective.update(struct.pack("<Q", len(label)))
        effective.update(label)
        _stream_digest(handle, data_start + start, end - start, effective)
    return effective.hexdigest(), excluded.hexdigest()


def effective_identity(path: Path, *, require_excluded_head: bool = True) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ValueError("PI0.5 effective identity needs a regular safetensors file")
    size = path.stat().st_size
    with path.open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError("Invalid PI0.5 safetensors header")
        header_length = struct.unpack("<Q", raw_length)[0]
        if not 2 <= header_length <= MAX_HEADER_BYTES or 8 + header_length > size:
            raise ValueError("Invalid PI0.5 safetensors header length")
        header = json.loads(handle.read(header_length))
        if not isinstance(header, dict):
            raise ValueError("Invalid PI0.5 safetensors header mapping")
        tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        has_excluded_head = UNUSED_EXPERT_HEAD in tensors
        if (require_excluded_head and not has_excluded_head) or len(tensors) < 100:
            raise ValueError("PI0.5 converter tensor inventory is incomplete")
        data_size = size - 8 - header_length
        spans = []
        for key, value in tensors.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                raise ValueError("Invalid PI0.5 tensor descriptor")
            offsets, shape, dtype = (
                value.get("data_offsets"),
                value.get("shape"),
                value.get("dtype"),
            )
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(item) is not int for item in offsets)
                or not 0 <= offsets[0] < offsets[1] <= data_size
                or not isinstance(shape, list)
                or any(type(item) is not int or item <= 0 for item in shape)
                or dtype != "BF16"
            ):
                raise ValueError(f"Invalid PI0.5 tensor descriptor: {key}")
            expected_bytes = 2
            for dimension in shape:
                expected_bytes *= dimension
            if offsets[1] - offsets[0] != expected_bytes:
                raise ValueError(f"PI0.5 tensor shape and data length differ: {key}")
            spans.append((offsets[0], offsets[1], key))
        spans.sort()
        position = 0
        for start, end, _ in spans:
            if start != position:
                raise ValueError("PI0.5 safetensors has overlapping or unbound data")
            position = end
        if position != data_size:
            raise ValueError("PI0.5 safetensors has trailing unbound data")
        ignored = tensors.get(UNUSED_EXPERT_HEAD)
        if ignored is not None and ignored["shape"] != [257152, 1024]:
            raise ValueError("Unexpected PI0.5 unused expert head shape")
        data_start = 8 + header_length
        effective_sha, ignored_sha = _hash_tensors(handle, tensors, data_start, UNUSED_EXPERT_HEAD)
    return {
        "schema_version": 1,
        "format": "pi05-bf16-safetensors-effective-identity",
        "effective_weight_sha256": effective_sha,
        "inference_tensor_count": len(tensors) - int(has_excluded_head),
        "excluded_tensor": (
            {
                "name": UNUSED_EXPERT_HEAD,
                "shape": ignored["shape"],
                "dtype": ignored["dtype"],
                "sha256": ignored_sha,
            }
            if ignored is not None
            else None
        ),
        "weight_size_bytes": size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = effective_identity(args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["effective_weight_sha256"])

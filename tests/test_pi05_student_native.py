import json
import struct

import pytest

from dexinf.artifacts import ArtifactError
from dexinf.models.pi05.building.student_weights import _expanded_bf16_hash, _prefix_proof


def _write_safetensors(path, tensors):
    header = {"__metadata__": {}}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def _prefix_tensors(*, corrupt=False):
    expanded = []
    for layer in range(18):
        for norm in ("input_layernorm", "post_attention_layernorm"):
            expanded.append(
                f"paligemma_with_expert.paligemma.model.language_model.layers.{layer}.{norm}.weight"
            )
    expanded.append("paligemma_with_expert.paligemma.model.language_model.norm.weight")
    expanded += [
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings."
        "patch_embedding.weight",
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings."
        "patch_embedding.bias",
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings."
        "position_embedding.weight",
    ]
    base = {name: ("BF16", [1], b"\x80\x3f") for name in expanded}
    student = {name: ("F32", [1], b"\x00\x00\x80\x3f") for name in expanded}
    exact = "paligemma_with_expert.paligemma.lm_head.weight"
    base[exact] = student[exact] = ("BF16", [1], b"\x00\x40")
    if corrupt:
        student[expanded[0]] = ("F32", [1], b"\x00\x00\x00\x40")
    return base, student


def test_prefix_proof_accepts_only_exact_bf16_expansions(tmp_path):
    base, student = _prefix_tensors()
    base_path, student_path = tmp_path / "base.safetensors", tmp_path / "student.safetensors"
    _write_safetensors(base_path, base)
    _write_safetensors(student_path, student)
    proof = _prefix_proof(student_path, base_path, {"effective_weight_sha256": "e" * 64})
    assert proof["tensor_count"] == 41
    assert proof["exact_byte_tensor_count"] == 1
    assert proof["exact_bf16_to_fp32_tensor_count"] == 40

    _, corrupted = _prefix_tensors(corrupt=True)
    _write_safetensors(student_path, corrupted)
    with pytest.raises(ArtifactError, match="prefix bytes differ"):
        _prefix_proof(student_path, base_path, {"effective_weight_sha256": "e" * 64})


def test_expanded_bf16_hash_rejects_truncated_payload(tmp_path):
    path = tmp_path / "truncated.safetensors"
    path.write_bytes(b"\0" * 8)
    with pytest.raises(ArtifactError, match="Truncated"):
        _expanded_bf16_hash(path, 0, {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]})

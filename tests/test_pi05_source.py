"""PI0.5 checkpoint bytes, generations and package exports stay bound together."""

import hashlib
import io
import json

import numpy as np
import pytest

from dexinf.artifacts import ArtifactError, file_record
from dexinf.client import _encode_image
from dexinf.models import definitions, export_model, get_definition, resolve_model
from dexinf.models.pi05 import source as pi05_source
from dexinf.models.pi05 import upstream as pi05_upstream
from dexinf.models.pi05.source import REQUIRED, SOURCE_MANIFEST
from dexinf.models.pi05.checkpoint_download import digest
from tools.scripts.serve_pi05_reference import reference_identity, upstream_observation
from tools.scripts.pi05_pytorch_parity import compare as compare_pi05_actions
from tools.scripts.pi05_audit_pytorch_conversion import UNUSED_EXPERT_HEAD, mapping_coverage
from tools.scripts.pi05_compare_stages import compare as compare_pi05_stages
from tools.scripts.pi05_trace_stages import fixture_observation
from dexinf.models.pi05.building.effective_identity import _hash_tensors
from tools.scripts.pi05_reference_benchmark import flatten_inputs


def checkpoint(tmp_path, monkeypatch):
    names = sorted(REQUIRED | {"params/ocdbt.process_0/d/test-shard"})
    objects = []
    for index, name in enumerate(names):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"fixture-{name}".encode())
        objects.append({"path": name, "generation": str(100 + index), **file_record(path)})
    manifest = {
        "source_bucket": "openpi-assets",
        "source_prefix": "checkpoints/pi05_libero/",
        "objects": objects,
    }
    (tmp_path / SOURCE_MANIFEST).write_text(json.dumps(manifest))
    monkeypatch.setattr(pi05_source, "_load_pinned", lambda _: manifest)
    return tmp_path


def test_pi05_source_roundtrip_and_identity(tmp_path, monkeypatch):
    source = checkpoint(tmp_path / "raw", monkeypatch)
    assert any(item["model_id"] == "pi05-libero" for item in definitions())
    resolved = resolve_model(source)
    assert resolved.definition["family"] == "pi05"
    assert resolved.effective_config["action_horizon"] == 10
    exported = export_model(resolved, tmp_path / "exported")
    assert resolve_model(exported).identity["model_sha256"] == resolved.identity["model_sha256"]


def test_pi05_source_rejects_changed_weights_and_unlisted_files(tmp_path, monkeypatch):
    source = checkpoint(tmp_path / "raw", monkeypatch)
    (source / "params/ocdbt.process_0/d/test-shard").write_bytes(b"changed")
    with pytest.raises(ArtifactError, match="content mismatch"):
        resolve_model(source)
    source = checkpoint(tmp_path / "fresh", monkeypatch)
    (source / "params/unlisted").write_bytes(b"hidden loader input")
    with pytest.raises(ArtifactError, match="Uninventoried"):
        resolve_model(source)


def test_pi05_source_rejects_fake_origin_and_duplicate_objects(tmp_path, monkeypatch):
    source = checkpoint(tmp_path / "raw", monkeypatch)
    manifest_path = source / SOURCE_MANIFEST
    manifest = json.loads(manifest_path.read_text())
    manifest["source_prefix"] = "checkpoints/pi0_libero/"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="pinned openpi"):
        resolve_model(source)
    manifest["source_prefix"] = "checkpoints/pi05_libero/"
    manifest["objects"].append(manifest["objects"][0])
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="duplicate"):
        resolve_model(source)


def test_gcs_crc32c_known_vector(tmp_path):
    path = tmp_path / "vector"
    path.write_bytes(b"123456789")
    size, _, _, crc32c = digest(path)
    assert size == 9
    assert crc32c == "4waSgw=="  # CRC32C 0xe3069283, GCS base64 encoding


def test_registered_pi05_inventory_is_content_pinned():
    pinned = pi05_source._load_pinned(get_definition("pi05-libero"))
    assert len(pinned["objects"]) == 16
    assert sum(item["size_bytes"] for item in pinned["objects"]) == 12_439_085_481


def test_pi05_reference_preserves_libero_pixels_and_rejects_other_shapes():
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    image[17, 23] = [4, 6, 8]
    request = {
        "schema_version": 1,
        "instruction": "pick up the block",
        "state": list(range(8)),
        "images": {
            name: _encode_image(image) for name in ("agentview_image", "robot0_eye_in_hand_image")
        },
    }
    observed = upstream_observation(request)
    assert np.array_equal(observed["observation/image"], image)
    assert observed["observation/image"][17, 23].tolist() == [4, 6, 8]
    assert observed["observation/state"].shape == (8,)
    request["images"]["agentview_image"] = _encode_image(np.zeros((256, 256, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="224x224"):
        upstream_observation(request)


def test_pi05_lerobot_verification_rejects_changed_python_source(tmp_path, monkeypatch):
    source = tmp_path / "lerobot"
    source.mkdir()
    module = source / "__init__.py"
    module.write_text("version = 1\n")
    record = {"lerobot/__init__.py": hashlib.sha256(module.read_bytes()).hexdigest()}
    expected = hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(pi05_upstream, "LEROBOT_PYTHON_TREE_SHA256", expected)
    assert pi05_upstream.verify_lerobot(tmp_path) == expected
    module.write_text("version = 2\n")
    with pytest.raises(ArtifactError, match="LeRobot Python source differs"):
        pi05_upstream.verify_lerobot(tmp_path)


def test_pi05_reference_identity_binds_tokenizer_and_fixed_noise():
    base = reference_identity("model", "source", "lerobot", "tokenizer", None)
    assert base != reference_identity("model", "source", "lerobot", "changed", None)
    assert base != reference_identity("model", "source", "lerobot", "tokenizer", "noise")


def test_pi05_reference_reports_runtime_separately_from_content_identity(monkeypatch):
    from types import SimpleNamespace

    from dexinf.models.pi05.reference import runtime_environment

    device = SimpleNamespace(platform="gpu", device_kind="RTX 4090 D", platform_version="CUDA 12")
    jax = SimpleNamespace(
        __version__="0.5.0",
        default_backend=lambda: "gpu",
        local_devices=lambda: [device],
        config=SimpleNamespace(jax_default_matmul_precision=None, jax_enable_x64=False),
    )
    jaxlib = SimpleNamespace(__version__="0.5.0")
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    info = runtime_environment(jax, jaxlib)
    assert info["backend"] == "jax"
    assert info["devices"][0]["kind"] == "RTX 4090 D"
    assert info["jax_default_matmul_precision"] == "None"
    assert info["jax_enable_x64"] is False
    assert info["xla_flags"] == "--xla_gpu_autotune_level=0"
    assert info["cuda_visible_devices"] == "6"
    assert info["response_action_dtype"] == "float32"


def test_pi05_finalizer_requires_audited_inference_weight_digest():
    from dexinf.models.pi05.building.conversion import (
        PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256,
        verify_effective_weight_identity,
    )

    identity = {
        "inference_tensor_count": 811,
        "effective_weight_sha256": PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256,
    }
    verify_effective_weight_identity(identity)
    with pytest.raises(ArtifactError, match="audited source conversion"):
        verify_effective_weight_identity({**identity, "effective_weight_sha256": "0" * 64})
    with pytest.raises(ArtifactError, match="audited source conversion"):
        verify_effective_weight_identity({**identity, "inference_tensor_count": 810})


def test_pi05_effective_identity_domain_is_a_stable_artifact_contract():
    """A branding rename must not re-identify unchanged weight bytes."""
    from io import BytesIO

    from dexinf.models.pi05.building.effective_identity import _hash_tensors

    tensors = {
        "fixture.weight": {
            "dtype": "BF16",
            "shape": [2],
            "data_offsets": [0, 4],
        },
    }
    effective, excluded = _hash_tensors(BytesIO(b"\x01\x02\x03\x04"), tensors, 0, "unused.weight")
    assert effective == "0e17fab8315a6e75f1e3a7e164213ff52c260cf0944cae3389250835f97fe43a"
    assert excluded == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_pi05_weight_extraction_preserves_bytes_and_tied_alias(tmp_path, monkeypatch):
    import struct

    from dexinf.models.pi05.building.effective_identity import effective_identity
    from dexinf.models.pi05.building import inference_weights as extraction
    from dexinf.models.pi05.building.inference_weights import (
        PALIGEMMA_EMBED,
        PALIGEMMA_HEAD,
        repack,
    )

    names = [f"tensor.{index:03d}" for index in range(810)] + [PALIGEMMA_HEAD]
    header = {"__metadata__": {PALIGEMMA_EMBED: PALIGEMMA_HEAD}}
    payload = bytearray()
    for index, name in enumerate(names):
        header[name] = {
            "dtype": "BF16",
            "shape": [1],
            "data_offsets": [len(payload), len(payload) + 2],
        }
        payload.extend(struct.pack("<H", index))
    unused = "paligemma_with_expert.gemma_expert.lm_head.weight"
    header[unused] = {
        "dtype": "BF16",
        "shape": [1],
        "data_offsets": [len(payload), len(payload) + 2],
    }
    payload.extend(b"\x01\x02")
    raw_header = json.dumps(header).encode()
    raw_header += b" " * (-len(raw_header) % 8)
    source, target = tmp_path / "source.safetensors", tmp_path / "target.safetensors"
    source.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + payload)

    record = repack(source, target)
    result = effective_identity(target, require_excluded_head=False)
    with target.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        target_header = json.loads(stream.read(length))
        target_payload = stream.read()
    assert record["tensor_count"] == 811
    assert unused not in target_header
    assert target_header["__metadata__"] == {PALIGEMMA_EMBED: PALIGEMMA_HEAD}
    assert target_payload == payload[:-2]
    assert result["inference_tensor_count"] == 811
    assert result["excluded_tensor"] is None

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "weights.safetensors").write_bytes(target.read_bytes())
    (candidate / "config.json").write_text(
        json.dumps(
            {
                "action_dim": 32,
                "action_horizon": 10,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "precision": "bfloat16",
            }
        )
    )
    (candidate / "norm_stats.json").write_text("test-norm")
    (candidate / "paligemma_tokenizer.model").write_bytes(b"test-tokenizer")
    files = {name: file_record(candidate / name) for name in extraction.CONTENTS}
    monkeypatch.setattr(extraction, "PINNED_SOURCE_SHA256", "source")
    monkeypatch.setattr(
        extraction, "PINNED_PI05_LIBERO_BF16_EFFECTIVE_SHA256", result["effective_weight_sha256"]
    )
    monkeypatch.setattr(
        extraction, "PALIGEMMA_TOKENIZER_SHA256", files["paligemma_tokenizer.model"]["sha256"]
    )
    monkeypatch.setattr(
        extraction,
        "_load_pinned",
        lambda _: {
            "objects": [
                {
                    "path": "assets/physical-intelligence/libero/norm_stats.json",
                    **files["norm_stats.json"],
                }
            ]
        },
    )
    manifest = {
        "schema_version": 1,
        "format": "pi05-inference-weights-candidate",
        "runnable": False,
        "model_id": "pi05-libero",
        "source_model_sha256": "source",
        "upstream_commit": get_definition("pi05-libero")["upstream_commit"],
        "effective_weight_sha256": result["effective_weight_sha256"],
        "tensor_count": 811,
        "excluded_tensor": unused,
        "tied_embedding_alias": {PALIGEMMA_EMBED: PALIGEMMA_HEAD},
        "files": files,
    }
    (candidate / "manifest.json").write_text(json.dumps(manifest))
    assert extraction.verify_candidate(candidate)["runnable"] is False
    with (candidate / "weights.safetensors").open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\xff")
    with pytest.raises(ArtifactError, match="file bytes changed"):
        extraction.verify_candidate(candidate)

    header["__metadata__"] = {}
    bad_header = json.dumps(header).encode()
    source.write_bytes(struct.pack("<Q", len(bad_header)) + bad_header + payload)
    with pytest.raises(ArtifactError, match="tied PaliGemma"):
        repack(source, tmp_path / "bad.safetensors")


def test_pi05_parity_reports_action_error_per_dimension():
    expected = np.zeros((10, 7), dtype=np.float64)
    actual = expected.copy()
    actual[1, 2] = 0.125
    report = compare_pi05_actions(actual, expected)
    assert report["max_abs"] == 0.125
    assert report["per_action_dim_max_abs"] == [0.0, 0.0, 0.125, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="invalid action tensor"):
        compare_pi05_actions(actual[:, :-1], expected)


def test_pi05_fixture_records_nested_transformed_arrays_without_pickle():
    values = flatten_inputs(
        {
            "image": {"base": np.zeros((2, 2, 3), dtype=np.uint8)},
            "mask": np.ones(2, dtype=bool),
            "optional": None,
        }
    )
    assert set(values) == {"transformed/image/base", "transformed/mask"}
    assert values["transformed/image/base"].dtype == np.uint8
    with pytest.raises(ValueError, match="Unsupported transformed"):
        flatten_inputs({"bad": object()})


def test_pi05_conversion_mapping_audit_separates_tied_aliases_from_missing_weights():
    expected = {
        "weight": np.zeros((2, 3)),
        "alias": np.zeros((2, 3)),
        "bias": np.zeros(2),
        UNUSED_EXPERT_HEAD: np.zeros(1),
    }
    supplied = {"weight": np.ones((2, 3)), "bias": np.ones(3), "stray": np.ones(1)}
    report = mapping_coverage(expected, supplied, {"alias": "weight"})
    assert report["tied_aliases"] == ["alias"]
    assert report["known_unmapped_unused"] == [UNUSED_EXPERT_HEAD]
    assert report["unresolved_missing"] == []
    assert report["unexpected"] == ["stray"]
    assert report["shape_mismatch"] == ["bias"]


def test_pi05_stage_trace_comparison_reports_first_differing_boundary(tmp_path):
    left = tmp_path / "jax.npz"
    right = tmp_path / "pytorch.npz"
    np.savez_compressed(
        left, image=np.zeros((1, 2), dtype=np.float32), velocity=np.ones((1, 2), dtype=np.float32)
    )
    np.savez_compressed(
        right,
        image=np.zeros((1, 2), dtype=np.float32),
        velocity=np.array([[1.0, 1.125]], dtype=np.float32),
    )
    report = compare_pi05_stages(left, right)
    assert report["stages"]["image"]["exact"]
    assert report["stages"]["velocity"]["max_abs"] == 0.125
    bfloat16_bits = np.array([[0x3F80, 0x3F80]], dtype=np.uint16).view("V2")
    np.savez_compressed(left, velocity=bfloat16_bits)
    np.savez_compressed(right, velocity=np.ones((1, 2), dtype=np.float32))
    assert compare_pi05_stages(left, right)["stages"]["velocity"]["exact"]
    assert compare_pi05_stages(left, right)["stages"]["velocity"]["max_abs"] == 0.0
    image = np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3)
    np.savez_compressed(left, **{"input_image/base_0_rgb": image})
    np.savez_compressed(right, **{"input_image/base_0_rgb": image.transpose(0, 3, 1, 2)})
    aligned = compare_pi05_stages(left, right)["stages"]["input_image/base_0_rgb"]
    assert aligned["exact"] and aligned["layout_alignment"] == "right_nchw_to_nhwc"


def test_pi05_stage_trace_requires_saved_fixed_noise(tmp_path):
    fixture = tmp_path / "fixture.npz"
    np.savez_compressed(
        fixture,
        base_image=np.zeros((224, 224, 3), dtype=np.uint8),
        wrist_image=np.zeros((224, 224, 3), dtype=np.uint8),
        state=np.zeros(8),
        prompt=np.asarray("pick the bowl"),
        noise=np.zeros((10, 32), dtype=np.float32),
    )
    observed, noise = fixture_observation(fixture)
    assert observed["prompt"] == "pick the bowl" and noise.shape == (10, 32)
    np.savez_compressed(
        fixture,
        base_image=observed["observation/image"],
        wrist_image=observed["observation/wrist_image"],
        state=observed["observation/state"],
        prompt=np.asarray("pick"),
        noise=np.zeros((10, 7), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="saved \\(10,32\\)"):
        fixture_observation(fixture)


def test_pi05_effective_weight_identity_excludes_only_unused_head_bytes():
    descriptors = {
        "used": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
        "unused": {"dtype": "BF16", "shape": [2], "data_offsets": [4, 8]},
    }
    first = _hash_tensors(io.BytesIO(b"ABCDWXYZ"), descriptors, 0, "unused")
    changed_unused = _hash_tensors(io.BytesIO(b"ABCD1234"), descriptors, 0, "unused")
    changed_used = _hash_tensors(io.BytesIO(b"BCDEWXYZ"), descriptors, 0, "unused")
    assert first[0] == changed_unused[0] and first[1] != changed_unused[1]
    assert first[0] != changed_used[0]


@pytest.mark.parametrize("variant", ["snapflow1", "unregistered-variant", None])
def test_pinned_orbax_package_rejects_relabelled_or_missing_variant(tmp_path, monkeypatch, variant):
    raw = checkpoint(tmp_path / "raw", monkeypatch)
    source = resolve_model(raw)
    package = export_model(source, tmp_path / "package")
    assert resolve_model(package).variant == "base"
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if variant is None:
        manifest.pop("variant")
    else:
        manifest["variant"] = variant
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="requires variant 'base'"):
        resolve_model(package)

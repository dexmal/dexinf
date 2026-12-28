from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dexinf.artifacts import file_record, read_json, write_json
from tools.scripts import export_snapflow_reference as exporter
from tools.scripts import compare_snapflow_reference as compare


def test_robo_native_request_rejects_lost_prompt_overrides():
    request = {
        "text": "pick the cup",
        "states": [0.0] * 14,
        "robot_type": "Aloha RoboTwin2",
        "speed": None,
    }
    wire = exporter.native_request(request, ["a.png", "b.png", "c.png"], "case-000", "a" * 64)
    assert list(wire["images"]) == exporter.CAMERAS
    assert wire["expected_bundle_sha256"] == "a" * 64
    for change in (
        {"speed": "1.0"},
        {"robot_type": "franka"},
        {"control_mode": "joint"},
    ):
        with pytest.raises(ValueError, match="metadata"):
            exporter.native_request({**request, **change}, ["a", "b", "c"], "x")
    for change in (
        {"states": [0.0] * 13},
        {"states": [float("nan")] * 14},
        {"text": "  "},
        {"states": [True] * 14},
    ):
        with pytest.raises(ValueError, match="finite state"):
            exporter.native_request({**request, **change}, ["a", "b", "c"], "x")


def test_cpu_bf16_noise_roundtrip_and_reject_wrong_or_nonfinite(tmp_path):
    torch = pytest.importorskip("torch")
    noise = exporter.fixed_noise(seed=123)
    assert noise.device.type == "cpu" and noise.shape == (1, 50, 32)
    assert torch.equal(noise, exporter.fixed_noise(seed=123))
    path = tmp_path / "noise.bf16"
    exporter.export_tensor(path, noise)
    assert path.stat().st_size == 3200
    assert torch.equal(noise.view(torch.uint16), exporter.fixed_noise(path).view(torch.uint16))
    path.write_bytes(b"short")
    with pytest.raises(ValueError, match="1600"):
        exporter.fixed_noise(path)
    path.write_bytes(bytes([0x80, 0x7F]) * 1600)
    with pytest.raises(ValueError, match="finite"):
        exporter.fixed_noise(path)


@pytest.mark.parametrize(
    "invalid",
    ["identity", "input_dtype", "output_dtype", "input_shape", "output_shape"],
)
def test_selected_vision_must_match_actual_io_and_engine_identity(invalid):
    torch = pytest.importorskip("torch")
    runner = SimpleNamespace(
        engine_identity={"sha256": "a" * 64, "bytes": 12},
        input_dtype=torch.float16,
        output_dtype=torch.float16,
        input_shape=(3, 3, 448, 448),
        output_shape=(3, 256, 2560),
    )
    expected = {"sha256": "a" * 64, "size_bytes": 12}
    exporter.validate_vision(runner, expected)
    if invalid == "identity":
        runner.engine_identity["sha256"] = "b" * 64
    elif invalid.endswith("dtype"):
        setattr(runner, invalid, torch.bfloat16)
    else:
        setattr(runner, invalid, (2,) + getattr(runner, invalid)[1:])
    with pytest.raises(ValueError):
        exporter.validate_vision(runner, expected)


@pytest.mark.parametrize("precision", ["fp32_mixed", "bf16_mixed"])
def test_capture_executes_real_student_sampler_and_preserves_fp16_pixels(
    tmp_path, monkeypatch, precision
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("opendm")
    import numpy as np
    from io import BytesIO
    from transformers import AutoProcessor
    from test_snapflow_reference import TinyProcessor, _student, _png
    from tools.scripts.eval.serve_snapflow_reference import ReferencePolicy

    if precision == "bf16_mixed":
        from dataclasses import replace
        import test_snapflow_dm05

        make_adapter = test_snapflow_dm05._adapter

        def make_bf16_adapter(*args, **kwargs):
            adapter = make_adapter(*args, **kwargs)
            adapter.recipe = replace(adapter.recipe, precision_policy="bf16_mixed")
            adapter.model.set_precision_policy("bf16_mixed")
            adapter.model.to(dtype=torch.bfloat16)
            return adapter

        monkeypatch.setattr(test_snapflow_dm05, "_adapter", make_bf16_adapter)
    package = _student(tmp_path)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: TinyProcessor())
    policy = ReferencePolicy.load(package, device="cpu", seed=42)
    data = policy.prepare(
        text="pick the cup",
        states=[0.0] * 14,
        images=[BytesIO(_png(color)) for color in ((13, 127, 203), (1, 2, 3), (7, 81, 199))],
        robot_type=None,
        speed=None,
        control_mode=None,
    )
    vlm = policy.adapter.model.model.vlm.model
    original_vision = vlm.get_image_features
    original_transform = policy.input_transform
    original_inference = policy.adapter.inference_action
    inputs_seen = []

    def runner(pixels):
        inputs_seen.append(pixels.clone())
        dtype = next(vlm.vision_tower.parameters()).dtype
        return original_vision(pixels.to(dtype=dtype), return_dict=True).pooler_output.to(
            torch.float16
        )

    import opendm.model.dm05.dm05_utils as dm05_utils

    target_calls = []
    linear_fp32 = dm05_utils.linear_fp32
    target = policy.adapter.model.model.target_time_mlp

    def observe_linear(value, module):
        if module is target.in_proj or module is target.out_proj:
            target_calls.append(module)
        return linear_fp32(value, module)

    handles = [
        module.register_forward_hook(lambda module, inputs, output: target_calls.append(module))
        for module in (target.in_proj, target.out_proj)
    ]
    noise = exporter.fixed_noise(seed=7)
    with (
        patch.object(dm05_utils, "linear_fp32", observe_linear),
        patch.object(policy.adapter, "velocity", wraps=policy.adapter.velocity) as velocity,
    ):
        with exporter.capture_reference(policy, runner) as captured:
            actions, _ = policy.predict(data, initial_noise=noise)
        assert velocity.call_count == 1
    for handle in handles:
        handle.remove()
    assert target_calls == [target.in_proj, target.out_proj]
    assert policy.dtype == (torch.bfloat16 if precision == "bf16_mixed" else torch.float32)
    assert captured["vision_calls"] == captured["adapter_calls"] == 1
    assert len(inputs_seen) == 1 and inputs_seen[0].dtype == torch.float16
    assert torch.equal(inputs_seen[0], captured["inputs"]["pixel_values"].to(torch.float16))
    assert not torch.equal(
        inputs_seen[0],
        captured["inputs"]["pixel_values"].to(torch.bfloat16).to(torch.float16),
    )
    assert torch.equal(captured["noise"].cpu(), noise.to(policy.dtype))
    full = captured["normalized_actions"]
    assert full.shape == (1, 50, 32) and not torch.count_nonzero(full[..., 14:])
    # Real _action_output_proj calls linear_fp32 even for the BF16 recipe;
    # subtracting that velocity promotes the full sampler output to FP32.
    assert full.dtype == torch.float32
    assert torch.count_nonzero(full - full.to(torch.bfloat16).float())
    tensors = exporter.export_normalized(tmp_path, full)
    primary = np.load(tmp_path / "normalized_actions.npy", allow_pickle=False)
    np.testing.assert_array_equal(primary, full[0].numpy())
    assert tensors["normalized_actions.npy"]["dtype"] == "torch.float32"
    assert tensors["rounded_reference_actions.bf16"]["derivation"].startswith("auxiliary")
    assert not (tmp_path / "normalized_actions.bf16").exists()
    expected = policy.output_transform(
        {
            "action": full[0, :, :14].float().numpy(),
            "state": data["state"],
            "meta_data": data["meta_data"],
        }
    )["action"]
    np.testing.assert_array_equal(actions, expected)
    assert policy.input_transform == original_transform
    assert policy.adapter.inference_action == original_inference
    assert vlm.get_image_features == original_vision
    golden = tmp_path / "golden"
    golden.mkdir()
    exporter.export_golden(
        golden,
        captured,
        {"text": "pick the cup", "states": [0.0] * 14},
        ["a.png", "b.png", "c.png"],
        policy.package,
    )
    manifest = read_json(golden / "manifest.json")
    assert manifest["request"]["image_keys"] == exporter.CAMERAS
    assert manifest["tensors"]["pixel_values"]["dtype"] == "<f4"
    assert len(np.fromfile(golden / "golden-normalized_state.bin", dtype="<f4")) == 14


def _comparison(tmp_path, *, dtype="bfloat16", legacy=False):
    import numpy as np

    root = tmp_path / "reference"
    case = root / "case-000"
    case.mkdir(parents=True)
    (root / "noise.bf16").write_bytes(b"\0" * 3200)
    np.save(
        case / "normalized_actions.npy",
        np.zeros((50, 32), dtype=np.float32),
        allow_pickle=False,
    )
    (case / "rounded_reference_actions.bf16").write_bytes(b"\0" * 3200)
    np.save(case / "actions.npy", np.zeros((50, 14)), allow_pickle=False)
    write_json(case / "native-request.json", {"request_id": "case-000"})
    record = {
        "directory": "case-000",
        "native_request": file_record(case / "native-request.json"),
        "actions": file_record(case / "actions.npy"),
        "tensors": {
            "normalized_actions.npy": file_record(case / "normalized_actions.npy"),
            "rounded_reference_actions.bf16": {
                **file_record(case / "rounded_reference_actions.bf16"),
                "derivation": "auxiliary_cast_of_actual_reference_to_bf16_not_primary_parity",
            },
        },
    }
    write_json(case / "case.json", record)
    write_json(
        root / "reference.json",
        {
            "kind": "snapflow_native_reference",
            "status": "reference_complete",
            "source": {"model_sha256": "a" * 64},
            "bundle_sha256": "b" * 64,
            "noise": file_record(root / "noise.bf16"),
            "cases": [record],
        },
    )
    native = tmp_path / "native.json"
    write_json(
        native,
        {
            "diagnostic_noise_sha256": file_record(root / "noise.bf16")["sha256"],
            "bundle_sha256": "b" * 64,
            "model_id": "dm05-robotwin2",
            "shape": [50, 14],
            "request_id": "case-000",
            "actions": np.zeros((50, 14)).tolist(),
        },
    )
    dump = tmp_path / "dump"
    dump.mkdir()
    suffix, itemsize = ("f32", 4) if dtype == "float32" else ("bf16", 2)
    tensors = {}
    for role, stem in (("actions", "action_a"), ("linear_update", "linear_update")):
        name = f"{stem}.{suffix}"
        (dump / name).write_bytes(b"\0" * 50 * 32 * itemsize)
        tensors[role] = {
            "file": name,
            "dtype": dtype,
            "shape": [1, 50, 32],
            "bytes": 50 * 32 * itemsize,
        }
    if not legacy:
        write_json(
            dump / "action_output.json",
            {
                "schema_version": 1,
                "kind": "dm05_native_action_dump",
                "native_abi_version": 10,
                "sampling_mode": ("public_snapflow1_fp32" if dtype == "float32" else "snapflow1"),
                "linear_update_semantics": "velocity_before_clamp",
                **tensors,
            },
        )
    return SimpleNamespace(
        reference=root,
        case="case-000",
        native_actions=native,
        native_dump=dump,
        legacy_bf16_dump=legacy,
        out=tmp_path / "comparison.json",
    )


def test_cpu_comparison_reports_all_dims_and_distinguishes_bits(tmp_path):
    pytest.importorskip("numpy")
    args = _comparison(tmp_path)
    path = args.native_dump / "action_a.bf16"
    bits = bytearray(path.read_bytes())
    bits[1] = 0x80  # -0 vs +0 differs in BF16 bytes, equals numerically.
    path.write_bytes(bits)
    result = compare.run(args)
    assert result["full_normalized"]["shape"] == [50, 32]
    assert result["full_normalized"]["numerical_mismatches"] == 0
    assert result["rounded_reference_auxiliary"]["bf16_bit_mismatches"] == 1
    assert result["effective_normalized"]["shape"] == [50, 14]
    assert result["acceptance"] == "not_assessed"
    assert not (args.reference / "validation/status.json").exists()


@pytest.mark.parametrize(
    "bad",
    [
        "noise",
        "bundle",
        "shape",
        "request",
        "dump_size",
        "dump_nonfinite",
        "masked",
        "changed_reference",
    ],
)
def test_comparison_rejects_mismatched_or_invalid_evidence(tmp_path, bad):
    pytest.importorskip("numpy")
    args = _comparison(tmp_path)
    native = read_json(args.native_actions)
    key = {
        "noise": "diagnostic_noise_sha256",
        "bundle": "bundle_sha256",
        "shape": "shape",
        "request": "request_id",
    }.get(bad)
    if key:
        native[key] = "wrong"
        write_json(args.native_actions, native)
    elif bad == "changed_reference":
        (args.reference / "noise.bf16").write_bytes(b"changed")
    else:
        path = args.native_dump / "action_a.bf16"
        if bad == "dump_size":
            path.write_bytes(b"short")
        else:
            payload = bytearray(path.read_bytes())
            index = 0 if bad == "dump_nonfinite" else 14 * 2
            payload[index : index + 2] = b"\x80\x7f" if bad == "dump_nonfinite" else b"\x80\x3f"
            path.write_bytes(payload)
    with pytest.raises(ValueError):
        compare.run(args)
    assert not args.out.exists()


def test_bundle_vision_binding_uses_content_identity_after_relocation(tmp_path, monkeypatch):
    source = SimpleNamespace(
        identity={
            "source_uri": "/relocated/student",
            "model_sha256": "a" * 64,
            "revision": None,
            "files": {"model.safetensors": {"sha256": "c" * 64}},
        }
    )
    (tmp_path / "dm05.toml").write_text(
        'sampling_mode="snapflow1"\ndiffusion_steps=1\nvision_engine="vision.engine"\n'
    )
    (tmp_path / "vision.engine").write_bytes(b"student vision")
    (tmp_path / "manifest.json").write_text("{}")
    bundle = {
        "source": {**source.identity, "source_uri": "/build/student"},
        "model_id": "dm05-robotwin2",
        "variant": "snapflow1",
        "plan": "bf16_mixed",
        "runtime": {"dm05": {"config": "dm05.toml"}},
        "files": {"vision.engine": file_record(tmp_path / "vision.engine")},
    }
    monkeypatch.setattr(exporter, "load_bundle", lambda *a, **kw: bundle)
    args = SimpleNamespace(bundle=tmp_path, vision_engine=None)
    engine, digest = exporter.select_vision(args, source)
    assert engine == tmp_path / "vision.engine" and len(digest) == 64
    (tmp_path / "teacher.engine").write_bytes(b"teacher vision")
    args.vision_engine = tmp_path / "teacher.engine"
    with pytest.raises(ValueError, match="differs"):
        exporter.select_vision(args, source)
    args.vision_engine = None
    bundle["source"]["model_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="exact RoboTwin student"):
        exporter.select_vision(args, source)


def test_primary_comparison_does_not_hide_fp32_error_behind_bf16_rounding(tmp_path):
    np = pytest.importorskip("numpy")
    args = _comparison(tmp_path)
    directory = args.reference / "case-000"
    reference = np.zeros((50, 32), dtype=np.float32)
    reference[0, 0] = 1.001
    np.save(directory / "normalized_actions.npy", reference, allow_pickle=False)
    rounded = np.zeros((50, 32), dtype="<u2")
    rounded[0, 0] = 0x3F80  # BF16 1.0
    rounded.tofile(directory / "rounded_reference_actions.bf16")
    rounded.tofile(args.native_dump / "action_a.bf16")
    record = read_json(directory / "case.json")
    for name in ("normalized_actions.npy", "rounded_reference_actions.bf16"):
        record["tensors"][name].update(file_record(directory / name))
    write_json(directory / "case.json", record)
    manifest = read_json(args.reference / "reference.json")
    manifest["cases"] = [record]
    write_json(args.reference / "reference.json", manifest)
    result = compare.run(args)
    assert result["full_normalized"]["max_abs"] == pytest.approx(0.001, abs=1e-7)
    assert result["effective_normalized"]["numerical_mismatches"] == 1
    auxiliary = result["rounded_reference_auxiliary"]
    assert auxiliary["bf16_bit_mismatches"] == 0
    assert auxiliary["native_vs_rounded_reference"]["max_abs"] == 0
    assert auxiliary["reference_rounding_error"]["max_abs"] > 0


def test_fp32_native_primary_is_not_rounded_before_comparison(tmp_path):
    np = pytest.importorskip("numpy")
    args = _comparison(tmp_path, dtype="float32")
    values = np.zeros((50, 32), dtype="<f4")
    values[0, 0] = 1.001
    values.tofile(args.native_dump / "action_a.f32")
    result = compare.run(args)
    assert result["native_output"]["dtype"] == "float32"
    assert result["native_output"]["metadata"]
    assert result["full_normalized"]["actual_at_max"] == float(values[0, 0])
    auxiliary = result["rounded_reference_auxiliary"]
    assert auxiliary["native_cast_to_bf16"]
    assert auxiliary["native_rounding_error"]["max_abs"] == pytest.approx(0.001, abs=1e-7)
    assert auxiliary["native_vs_rounded_reference"]["actual_at_max"] == 1.0


@pytest.mark.parametrize(
    "bad",
    [
        "abi",
        "sampling",
        "dtype",
        "file",
        "shape",
        "boolean_shape",
        "bytes",
        "boolean_bytes",
        "semantics",
        "missing_metadata",
        "mixed_dtype",
        "fp32_short",
        "fp32_nonfinite",
        "velocity_short",
        "velocity_nonfinite",
        "public_bf16",
        "metadata_bypass",
    ],
)
def test_typed_native_dump_rejects_mistype_and_malformed_outputs(tmp_path, bad):
    np = pytest.importorskip("numpy")
    args = _comparison(tmp_path, dtype="float32")
    path = args.native_dump / "action_output.json"
    metadata = read_json(path)
    if bad == "abi":
        metadata["native_abi_version"] = 9
    elif bad == "sampling":
        metadata["sampling_mode"] = "unknown"
    elif bad == "dtype":
        metadata["actions"]["dtype"] = "bfloat16"
    elif bad == "file":
        metadata["actions"]["file"] = "../action_a.f32"
    elif bad == "shape":
        metadata["actions"]["shape"] = [50, 32]
    elif bad == "boolean_shape":
        metadata["actions"]["shape"] = [True, 50, 32]
    elif bad == "bytes":
        metadata["actions"]["bytes"] = 3200
    elif bad == "boolean_bytes":
        metadata["actions"]["bytes"] = True
    elif bad == "semantics":
        metadata["linear_update_semantics"] = "velocity_after_clamp"
    elif bad == "mixed_dtype":
        (args.native_dump / "action_a.bf16").write_bytes(b"\0" * 3200)
    elif bad in ("fp32_short", "velocity_short"):
        name = "action_a.f32" if bad == "fp32_short" else "linear_update.f32"
        (args.native_dump / name).write_bytes(b"short")
    elif bad in ("fp32_nonfinite", "velocity_nonfinite"):
        values = np.zeros((50, 32), dtype="<f4")
        values[0, 0] = np.nan
        name = "action_a.f32" if bad == "fp32_nonfinite" else "linear_update.f32"
        values.tofile(args.native_dump / name)
    elif bad == "public_bf16":
        (args.native_dump / "action_a.f32").unlink()
        (args.native_dump / "action_a.bf16").write_bytes(b"\0" * 3200)
    elif bad == "metadata_bypass":
        args.legacy_bf16_dump = True
    write_json(path, metadata)
    if bad == "missing_metadata":
        path.unlink()
    with pytest.raises(ValueError):
        compare.run(args)
    assert not args.out.exists()


def test_old_bf16_dump_requires_explicit_legacy_opt_in(tmp_path):
    pytest.importorskip("numpy")
    args = _comparison(tmp_path, legacy=True)
    args.legacy_bf16_dump = False
    with pytest.raises(ValueError, match="legacy-bf16-dump"):
        compare.run(args)
    args.legacy_bf16_dump = True
    result = compare.run(args)
    assert result["native_output"]["legacy_bf16_opt_in"]
    assert result["native_output"]["native_abi_version"] is None
    assert result["native_output"]["metadata"] is None


def test_auxiliary_bf16_cast_uses_ties_to_even_and_preserves_signed_zero():
    np = pytest.importorskip("numpy")
    values = np.array([0, 0x80000000, 0x3F808000, 0x3F818000], dtype="<u4").view("<f4")
    bits, _ = compare.round_bf16(values)
    assert bits.tolist() == [0, 0x8000, 0x3F80, 0x3F82]

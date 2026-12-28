#!/usr/bin/env python3
"""Compare exported student oracle and native diagnostic outputs on CPU.

Reports full/internal, effective, and API action errors without choosing a
numerical acceptance threshold or changing bundle validation status.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dexinf.artifacts import (  # noqa: E402
    contained_file,
    file_record,
    read_json,
    utc8_now,
    write_json,
)


def read_bf16(path, shape):
    import numpy as np

    payload = Path(path).read_bytes()
    if len(payload) != int(np.prod(shape)) * 2:
        raise ValueError(f"BF16 tensor does not match required shape {shape}")
    bits = np.frombuffer(payload, dtype="<u2").reshape(shape)
    values = (bits.astype("<u4") << 16).view("<f4")
    if not np.isfinite(values).all():
        raise ValueError("Native or reference normalized actions contain nonfinite values")
    return bits, values


def read_native_dump(directory, *, legacy_bf16=False):
    """Read typed ABI10 outputs; older dumps require an explicit opt-in."""
    import numpy as np

    directory = directory.resolve(strict=True)
    metadata_path = directory / "action_output.json"
    if legacy_bf16:
        if metadata_path.exists():
            raise ValueError("Legacy opt-in cannot bypass native dump metadata")
        metadata = {
            "sampling_mode": "legacy_untyped_bf16",
            "native_abi_version": None,
        }
        dtype = "bfloat16"
    else:
        if not metadata_path.exists():
            raise ValueError(
                "Native action_output.json is required; old ABI9 dumps need "
                "explicit --legacy-bf16-dump"
            )
        metadata = read_json(contained_file(directory, "action_output.json"))
        if (
            type(metadata.get("schema_version")) is not int
            or metadata["schema_version"] != 1
            or type(metadata.get("native_abi_version")) is not int
            or metadata["native_abi_version"] != 10
            or metadata.get("kind") != "dm05_native_action_dump"
        ):
            raise ValueError("Expected a typed ABI10 native action dump")
        mode = metadata.get("sampling_mode")
        if mode == "public_snapflow1_fp32":
            dtype = "float32"
            if metadata.get("linear_update_semantics") != "velocity_before_clamp":
                raise ValueError("Public SnapFlow dump must contain unclamped velocity")
        elif mode in ("snapflow1", "legacy_euler"):
            dtype = "bfloat16"
        else:
            raise ValueError("Unknown native dump sampling mode")

    suffix, itemsize = ("f32", 4) if dtype == "float32" else ("bf16", 2)
    other_suffix = "bf16" if suffix == "f32" else "f32"
    outputs = {}
    evidence = {}
    for role, stem in (("actions", "action_a"), ("linear_update", "linear_update")):
        name = f"{stem}.{suffix}"
        if (directory / f"{stem}.{other_suffix}").exists():
            raise ValueError("Native dump contains mixed or incorrectly typed outputs")
        if not legacy_bf16:
            record = metadata.get(role)
            if (
                not isinstance(record, dict)
                or record.get("file") != name
                or record.get("dtype") != dtype
                or record.get("shape") != [1, 50, 32]
                or any(type(value) is not int for value in record["shape"])
                or type(record.get("bytes")) is not int
                or record["bytes"] != 50 * 32 * itemsize
            ):
                raise ValueError(f"Native {role} dtype/file/shape/bytes contract differs")
        path = contained_file(directory, name)
        if dtype == "bfloat16":
            bits, values = read_bf16(path, (50, 32))
        else:
            payload = path.read_bytes()
            if len(payload) != 50 * 32 * itemsize:
                raise ValueError("FP32 native tensor does not match required shape")
            values = np.frombuffer(payload, dtype="<f4").reshape(50, 32)
            if not np.isfinite(values).all():
                raise ValueError("Native FP32 output contains nonfinite values")
            bits = None
        outputs[role] = values
        evidence[role] = {"file": name, "dtype": dtype, **file_record(path)}
        if role == "actions":
            outputs["bf16_bits"] = bits
    return outputs, {
        "dtype": dtype,
        "sampling_mode": metadata["sampling_mode"],
        "native_abi_version": metadata["native_abi_version"],
        "metadata": None if legacy_bf16 else file_record(metadata_path),
        "legacy_bf16_opt_in": legacy_bf16,
        "tensors": evidence,
    }


def round_bf16(values):
    """Auxiliary IEEE round-to-nearest-even BF16 cast, with no Torch dependency."""
    import numpy as np

    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded_bits = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")
    rounded = (rounded_bits.astype("<u4") << 16).view("<f4")
    if not np.isfinite(rounded).all():
        raise ValueError("Auxiliary BF16 cast overflowed")
    return rounded_bits, rounded


def error_stats(actual, expected):
    import numpy as np

    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not actual.size:
        raise ValueError("Comparison arrays must have identical nonempty shapes")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Action comparison requires only finite values")
    error = actual.astype(np.float64) - expected.astype(np.float64)
    absolute = np.abs(error)
    index = list(np.unravel_index(absolute.argmax(), absolute.shape))
    return {
        "shape": list(actual.shape),
        "max_abs": float(absolute.max()),
        "mean_abs": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "numerical_mismatches": int(np.count_nonzero(error)),
        "max_abs_index": [int(i) for i in index],
        "actual_at_max": float(actual[tuple(index)]),
        "reference_at_max": float(expected[tuple(index)]),
    }


def run(args):
    import numpy as np

    if args.out.exists():
        raise ValueError("Refusing to overwrite a comparison record")
    root = args.reference.resolve(strict=True)
    reference = read_json(root / "reference.json")
    if (
        reference.get("kind") != "snapflow_native_reference"
        or reference.get("status") != "reference_complete"
    ):
        raise ValueError("Expected a completed student oracle export")
    cases = [case for case in reference["cases"] if case["directory"] == args.case]
    if len(cases) != 1:
        raise ValueError("Case must identify exactly one exported reference")
    case = cases[0]
    directory = contained_file(root, f"{args.case}/case.json").parent
    if read_json(directory / "case.json") != case:
        raise ValueError("Case record differs from the reference inventory")

    def checked(path, expected):
        actual = file_record(path)
        if actual != {key: expected[key] for key in ("sha256", "size_bytes")}:
            raise ValueError("Reference evidence changed after export")
        return actual

    checked(root / "noise.bf16", reference["noise"])
    checked(directory / "native-request.json", case["native_request"])
    checked(
        directory / "normalized_actions.npy",
        case["tensors"]["normalized_actions.npy"],
    )
    checked(directory / "actions.npy", case["actions"])
    native = read_json(args.native_actions)
    if (
        native.get("diagnostic_noise_sha256") != reference["noise"]["sha256"]
        or native.get("model_id") != "dm05-robotwin2"
        or native.get("shape") != [50, 14]
        or native.get("request_id") != args.case
    ):
        raise ValueError("Native response must match the exact noise, model, case and output shape")
    if (
        reference.get("bundle_sha256") is not None
        and native.get("bundle_sha256") != reference["bundle_sha256"]
    ):
        raise ValueError("Native output belongs to another bundle")
    expected = np.load(directory / "normalized_actions.npy", allow_pickle=False)
    if expected.dtype != np.float32 or expected.shape != (50, 32):
        raise ValueError("Primary reference must preserve actual float32 normalized [50,32] values")
    rounded_record = case["tensors"]["rounded_reference_actions.bf16"]
    if (
        rounded_record.get("derivation")
        != "auxiliary_cast_of_actual_reference_to_bf16_not_primary_parity"
    ):
        raise ValueError("Rounded reference must be explicitly labeled as auxiliary")
    checked(directory / "rounded_reference_actions.bf16", rounded_record)
    expected_bits, rounded_expected = read_bf16(
        directory / "rounded_reference_actions.bf16", (50, 32)
    )
    outputs, native_contract = read_native_dump(
        args.native_dump, legacy_bf16=getattr(args, "legacy_bf16_dump", False)
    )
    actual = outputs["actions"]
    actual_bits = outputs["bf16_bits"]
    rounded_actual = actual
    if actual_bits is None:
        actual_bits, rounded_actual = round_bf16(actual)
    if np.count_nonzero(actual[:, 14:]) or np.count_nonzero(expected[:, 14:]):
        raise ValueError("Masked normalized dimensions must remain zero in both implementations")
    api = np.asarray(native["actions"], dtype=np.float64)
    expected_api = np.load(directory / "actions.npy", allow_pickle=False)
    if api.shape != (50, 14) or expected_api.shape != (50, 14):
        raise ValueError("API action arrays must both have shape [50,14]")
    result = {
        "schema_version": 1,
        "kind": "snapflow_native_comparison",
        "status": "compared",
        "created_at_utc8": utc8_now(),
        "bundle_sha256": reference.get("bundle_sha256"),
        "source_model_sha256": reference["source"]["model_sha256"],
        "reference_prefix_backend": reference.get("prefix_backend", "unspecified"),
        "case": args.case,
        "noise_sha256": reference["noise"]["sha256"],
        "native_output": native_contract,
        "full_normalized": error_stats(actual, expected),
        "rounded_reference_auxiliary": {
            "scope": "after_artificial_bf16_rounding_only_not_primary_parity",
            "native_cast_to_bf16": native_contract["dtype"] == "float32",
            "bf16_bit_mismatches": int(np.count_nonzero(actual_bits != expected_bits)),
            "native_vs_rounded_reference": error_stats(rounded_actual, rounded_expected),
            "native_rounding_error": error_stats(rounded_actual, actual),
            "reference_rounding_error": error_stats(rounded_expected, expected),
        },
        "effective_normalized": error_stats(actual[:, :14], expected[:, :14]),
        "absolute_qpos_actions": error_stats(api, expected_api),
        "evidence": {
            "reference": file_record(root / "reference.json"),
            "native_actions": file_record(args.native_actions),
            "native_normalized": native_contract["tensors"]["actions"],
        },
        "acceptance": "not_assessed",
        "quality": "not_evaluated",
        "notes": [
            "Diagnostic dumps affect timing; this is not a latency benchmark.",
            "The native dump has no signed request identity: use an empty unique dump directory per invocation.",
            "Unbound engine-only exports cannot certify that native used the same model bundle.",
        ],
    }
    write_json(args.out, result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--case", default="case-000")
    parser.add_argument("--native-actions", type=Path, required=True)
    parser.add_argument("--native-dump", type=Path, required=True)
    parser.add_argument(
        "--legacy-bf16-dump",
        action="store_true",
        help="Explicitly read historical ABI9 BF16 dumps without action_output.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import json

    print(json.dumps(run(parse_args()), indent=2))

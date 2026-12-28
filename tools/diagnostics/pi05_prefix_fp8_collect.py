"""Collect Prefix-MLP BF16 boundaries from an actual native PI0.5 model.

Run this program in a fresh process for each compiled geometry. It executes
the normal native forward and reads the diagnostic boundary ABI afterwards;
it never derives a 712-token input by slicing a 968-token activation.
"""

from __future__ import annotations

import argparse
import ctypes as C
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from dexinf.artifacts import hash_file as digest

FORMAT = "pi05-prefix-fp8-native-cohort-v2"
LAYERS, HIDDEN, INTERMEDIATE = 17, 2048, 16384
VALID_ROWS = (544, 712, 968)


class Weight(C.Structure):
    _fields_ = [
        ("name", C.c_char_p),
        ("data", C.c_void_p),
        ("elements", C.c_size_t),
        ("shape", C.POINTER(C.c_int64)),
        ("rank", C.c_size_t),
    ]


def load_manifest(path: Path, role: str, bundle_sha: str):
    manifest = json.loads(path.read_text())
    if (
        manifest.get("format") != FORMAT
        or manifest.get("split") != role
        or manifest.get("scope") != f"pi05-prefix-fp8-{role}"
        or manifest.get("disjoint_from_parity_replay_and_other_split") is not True
        or manifest.get("bundle_manifest_sha256") != bundle_sha
    ):
        raise ValueError("Native cohort manifest contract or bundle identity differs")
    expected = 120 if role == "calibration" else 40
    records = manifest.get("samples")
    if not isinstance(records, list) or len(records) != expected:
        raise ValueError(f"Expected {expected} {role} samples")
    result, semantics = [], set()
    for record in records:
        source = Path(record["file"])
        if not source.is_absolute():
            source = path.parent / source
        source = source.resolve(strict=True)
        if digest(source) != record.get("sha256"):
            raise ValueError(f"Cohort file hash differs: {source}")
        semantic = str(record.get("semantic_sha256", ""))
        if len(semantic) != 64 or semantic in semantics:
            raise ValueError(f"Invalid or duplicate semantic input: {source}")
        semantics.add(semantic)
        result.append((source, record))
    return manifest, result


def observation(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        base, wrist = data["base_image"].copy(), data["wrist_image"].copy()
        state, prompt = data["state"].copy(), str(data["prompt"])
    if (
        base.shape != (224, 224, 3)
        or wrist.shape != base.shape
        or base.dtype != np.uint8
        or wrist.dtype != np.uint8
        or state.shape != (8,)
        or not np.isfinite(state).all()
        or not prompt
    ):
        raise ValueError(f"Invalid PI0.5 cohort observation: {path}")
    return {
        "observation/image": base,
        "observation/wrist_image": wrist,
        "observation/state": state,
        "prompt": prompt,
    }


def bf16_float(bits: np.ndarray) -> np.ndarray:
    """Convert BF16 bit patterns to float32 exactly."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


@dataclass
class Range:
    max_abs: float = 0.0
    rows: int = 0
    elements: int = 0

    def update(self, bits: np.ndarray, row_count: int) -> None:
        current = float(np.max(np.abs(bf16_float(bits))))
        if not np.isfinite(current):
            raise ValueError("Nonfinite native Prefix MLP activation")
        self.max_abs = max(self.max_abs, current)
        self.rows += row_count
        self.elements += bits.size

    def record(self) -> dict:
        return {"max_abs": self.max_abs, "rows": self.rows, "elements": self.elements}


def configure(lib) -> None:
    lib.pi05_model_last_error.restype = C.c_char_p
    lib.pi05_model_prefix_tokens.restype = C.c_int
    lib.pi05_model_create.argtypes = [
        C.c_char_p,
        C.c_int,
        C.POINTER(Weight),
        C.c_size_t,
        C.POINTER(C.c_void_p),
    ]
    lib.pi05_model_forward.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
    ]
    lib.pi05_model_diagnostic_prefix_mlp.argtypes = [
        C.c_void_p,
        C.c_size_t,
        C.POINTER(C.c_uint16),
        C.c_size_t,
        C.POINTER(C.c_uint16),
        C.c_size_t,
        C.POINTER(C.c_uint16),
        C.c_size_t,
        C.POINTER(C.c_size_t),
    ]
    if hasattr(lib, "pi05_model_configure_vision_trt"):
        lib.pi05_model_configure_vision_trt.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
    lib.pi05_model_destroy.argtypes = [C.c_void_p]


def collect(args: argparse.Namespace) -> dict:
    import torch
    from safetensors import safe_open
    from dexinf.models.pi05.tokenizer import Pi05Tokenizer
    from dexinf.models.pi05.transforms import Pi05LiberoTransforms

    if args.device != "cuda:0" or not torch.cuda.is_available():
        raise ValueError("Run in a GPU-isolated container with the assigned GPU as cuda:0")
    for path in (args.library, args.weights, args.vision, args.bundle / "manifest.json"):
        path.resolve(strict=True)
    bundle_sha = digest(args.bundle / "manifest.json")
    _manifest, samples = load_manifest(args.input_manifest, args.role, bundle_sha)
    lib = C.CDLL(str(args.library.resolve()))
    configure(lib)
    rows = int(lib.pi05_model_prefix_tokens())
    if rows not in VALID_ROWS:
        raise ValueError(f"Unexpected compiled native geometry: {rows}")
    if bool(args.vision_trt_helper) != bool(args.vision_trt_engine):
        raise ValueError("Vision TRT helper and engine must be supplied together")
    if args.vision_trt_helper:
        args.vision_trt_helper.resolve(strict=True)
        args.vision_trt_engine.resolve(strict=True)
        if rows not in (544, 712):
            raise ValueError("Vision TRT calibration requires compact native geometry")
        if not hasattr(lib, "pi05_model_configure_vision_trt"):
            raise ValueError("Native model lacks stable vision TRT configuration ABI")

    tensors, names, shapes = [], [], []
    with safe_open(str(args.weights), framework="pt", device="cpu") as source:
        for name in source.keys():
            tensor = source.get_tensor(name)
            if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
                raise ValueError(f"Unexpected native weight: {name}")
            tensors.append(tensor)
            names.append(name.encode())
            shapes.append((C.c_int64 * tensor.ndim)(*tensor.shape))
    descriptors = (Weight * len(tensors))(
        *[
            Weight(name, tensor.data_ptr(), tensor.numel(), shape, tensor.ndim)
            for name, tensor, shape in zip(names, tensors, shapes)
        ]
    )

    def check(code: int) -> None:
        if code:
            message = lib.pi05_model_last_error()
            raise RuntimeError(message.decode() if message else f"native error {code}")

    frontend = Pi05LiberoTransforms(
        args.bundle / "model/norm_stats.json",
        Pi05Tokenizer(args.bundle / "model/paligemma_tokenizer.model"),
    )
    arrays = {
        "mlp_input": np.empty(rows * HIDDEN, dtype=np.uint16),
        "down_input": np.empty(rows * INTERMEDIATE, dtype=np.uint16),
        "mlp_output": np.empty(rows * HIDDEN, dtype=np.uint16),
    }
    ranges = {str(layer): {name: Range() for name in arrays} for layer in range(LAYERS)}
    output = np.empty(10 * 32, dtype=np.float32)
    noise = np.zeros(10 * 32, dtype=np.float32)
    validation_capture = {}
    handle = C.c_void_p()
    check(
        lib.pi05_model_create(
            str(args.vision).encode(), 0, descriptors, len(tensors), C.byref(handle)
        )
    )
    try:
        if args.vision_trt_helper:
            check(
                lib.pi05_model_configure_vision_trt(
                    handle,
                    str(args.vision_trt_helper).encode(),
                    str(args.vision_trt_engine).encode(),
                )
            )
        for sample_index, (source, _record) in enumerate(samples):
            transformed = frontend.input(observation(source))
            images, image_masks, tokens, token_mask, _state = frontend.model_inputs(
                transformed, device=args.device
            )
            if [bool(value.item()) for value in image_masks] != [True, True, False]:
                raise ValueError("PI0.5 image mask contract differs")
            image_cpu = np.stack([value.cpu().numpy()[0] for value in images]).astype(
                np.float32, copy=False
            )
            token_cpu = tokens.cpu().numpy().astype(np.int32, copy=False)
            mask_cpu = token_mask.cpu().numpy().astype(np.uint8, copy=False)
            check(
                lib.pi05_model_forward(
                    handle,
                    image_cpu.ctypes.data,
                    image_cpu.size,
                    token_cpu.ctypes.data,
                    mask_cpu.ctypes.data,
                    token_cpu.size,
                    noise.ctypes.data,
                    noise.size,
                    output.ctypes.data,
                    output.size,
                )
            )
            if not np.isfinite(output).all():
                raise ValueError("Nonfinite native normalized action output")
            for layer in range(LAYERS):
                returned_rows = C.c_size_t()
                check(
                    lib.pi05_model_diagnostic_prefix_mlp(
                        handle,
                        layer,
                        arrays["mlp_input"].ctypes.data_as(C.POINTER(C.c_uint16)),
                        arrays["mlp_input"].size,
                        arrays["down_input"].ctypes.data_as(C.POINTER(C.c_uint16)),
                        arrays["down_input"].size,
                        arrays["mlp_output"].ctypes.data_as(C.POINTER(C.c_uint16)),
                        arrays["mlp_output"].size,
                        C.byref(returned_rows),
                    )
                )
                if returned_rows.value != rows:
                    raise RuntimeError("Diagnostic ABI returned a different geometry")
                for name, value in arrays.items():
                    ranges[str(layer)][name].update(value, rows)
                    if (
                        args.role == "validation"
                        and sample_index == 0
                        and layer == args.validation_layer
                    ):
                        validation_capture[name] = value.copy()
    finally:
        check(lib.pi05_model_destroy(handle))

    expected_rows = len(samples) * rows
    for layer in range(LAYERS):
        for name, value in ranges[str(layer)].items():
            width = INTERMEDIATE if name == "down_input" else HIDDEN
            if value.rows != expected_rows or value.elements != expected_rows * width:
                raise RuntimeError(f"Incomplete native capture: layer={layer} {name}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "format_version": 2,
        "scope": f"pi05-prefix-fp8-native-{args.role}-ranges",
        "created_at_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "role": args.role,
        "geometry": {
            "label": f"native_{rows}",
            "prefix_tokens": rows,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "executed_mlp_layers": LAYERS,
            "boundary_dtype": "bfloat16",
        },
        "activation": "gelu_pytorch_tanh with native BF16 boundaries",
        "effective_vision_precision": (
            "fp16_tensorrt" if args.vision_trt_helper else "frozen_torchscript_mixed_fp32_bf16"
        ),
        "assets": {
            "library": str(args.library.resolve()),
            "library_sha256": digest(args.library),
            "weights": str(args.weights.resolve()),
            "weights_sha256": digest(args.weights),
            "vision": str(args.vision.resolve()),
            "vision_sha256": digest(args.vision),
            "vision_backend": (
                "fp16_tensorrt_batch2" if args.vision_trt_helper else "bf16_torchscript"
            ),
            "vision_trt_helper": (
                str(args.vision_trt_helper.resolve()) if args.vision_trt_helper else None
            ),
            "vision_trt_helper_sha256": (
                digest(args.vision_trt_helper) if args.vision_trt_helper else None
            ),
            "vision_trt_engine": (
                str(args.vision_trt_engine.resolve()) if args.vision_trt_engine else None
            ),
            "vision_trt_engine_sha256": (
                digest(args.vision_trt_engine) if args.vision_trt_engine else None
            ),
            "bundle_manifest_sha256": bundle_sha,
        },
        "cohort": {
            "manifest": str(args.input_manifest.resolve()),
            "manifest_sha256": digest(args.input_manifest),
            "sample_count": len(samples),
            "semantic_sha256": [record["semantic_sha256"] for _, record in samples],
            "disjoint_from_parity_replay_and_other_split": True,
        },
        "noise": "all-zero float32; prefix computation is noise-independent",
        "layers": {
            layer: {name: value.record() for name, value in values.items()}
            for layer, values in ranges.items()
        },
        "collector_sha256": digest(Path(__file__).resolve()),
        "quality_claim": False,
    }
    if args.role == "validation":
        if set(validation_capture) != set(arrays):
            raise RuntimeError("Validation boundary capture is incomplete")
        capture = args.out.with_suffix(".npz")
        np.savez(capture, **validation_capture)
        result["validation_capture"] = {
            "file": capture.name,
            "sha256": digest(capture),
            "layer": args.validation_layer,
            "source_semantic_sha256": samples[0][1]["semantic_sha256"],
        }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("library", "weights", "vision", "bundle", "input-manifest", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--role", choices=("calibration", "validation"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vision-trt-helper", type=Path)
    parser.add_argument("--vision-trt-engine", type=Path)
    parser.add_argument("--validation-layer", type=int, default=0, choices=range(LAYERS))
    result = collect(parser.parse_args())
    print(
        json.dumps(
            {
                "scope": result["scope"],
                "geometry": result["geometry"]["label"],
                "samples": result["cohort"]["sample_count"],
            }
        )
    )

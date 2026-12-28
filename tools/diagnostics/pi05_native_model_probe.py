"""Diagnostic prepared-CPU probe for the actual native model ABI.

Uses a frozen model/vision artifact and a selectable orchestration library.
This is not the Rust HTTP/Policy acceptance benchmark. Separate processes must
be used for each library because its stage symbols are process-global.
"""

from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np


class Weight(C.Structure):
    _fields_ = [
        ("name", C.c_char_p),
        ("data", C.c_void_p),
        ("elements", C.c_size_t),
        ("shape", C.POINTER(C.c_int64)),
        ("rank", C.c_size_t),
    ]


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(args):
    receipt = args.library.with_name("build-manifest.json")
    if receipt.is_file() and "-DPI05_THOR_MIXED_MODEL=1" in json.loads(receipt.read_text()).get(
        "command", []
    ):
        raise ValueError(
            "Thor FP8 requires the execution-bundle loader for calibrated NVFP4; "
            "use tools.diagnostics.pi05_rust_execution_smoke"
        )
    import torch
    from safetensors import safe_open

    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    lib = C.CDLL(str(args.library.resolve()))
    lib.pi05_model_last_error.restype = C.c_char_p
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
    lib.pi05_model_sample_noise.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pi05_model_destroy.argtypes = [C.c_void_p]

    def check(result):
        if result:
            raise RuntimeError(lib.pi05_model_last_error().decode())

    tensors, shapes, names = [], [], []
    with safe_open(str(args.weights), framework="pt", device="cpu") as f:
        for name in f.keys():
            tensor = f.get_tensor(name)
            if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
                raise ValueError(f"Unexpected source tensor: {name}")
            tensors.append(tensor)
            names.append(name.encode())
            shapes.append((C.c_int64 * tensor.ndim)(*tensor.shape))
    descriptors = (Weight * len(tensors))(
        *[
            Weight(name, tensor.data_ptr(), tensor.numel(), shape, tensor.ndim)
            for name, tensor, shape in zip(names, tensors, shapes)
        ]
    )
    handle = C.c_void_p()
    t0 = time.perf_counter()
    check(
        lib.pi05_model_create(
            str(args.vision).encode(), 0, descriptors, len(tensors), C.byref(handle)
        )
    )
    startup_ms = (time.perf_counter() - t0) * 1000
    fixtures = []
    records = []
    try:
        for option in (
            "invariant_cache",
            "masked_image_cache",
            "gpu_prefix_assembly",
            "prefix_graph",
            "mask_layout_cache",
        ):
            enabled = getattr(args, option)
            if enabled is not None:
                fn = getattr(lib, "pi05_model_diagnostic_" + option)
                fn.argtypes = [C.c_void_p, C.c_int]
                check(fn(handle, enabled))
        if bool(args.vision_trt_helper) != bool(args.vision_trt_engine):
            raise ValueError("Vision TRT helper and engine must be supplied together")
        if args.vision_trt_helper:
            fn = lib.pi05_model_diagnostic_vision_trt
            fn.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
            check(
                fn(
                    handle,
                    str(args.vision_trt_helper).encode(),
                    str(args.vision_trt_engine).encode(),
                )
            )
        if bool(args.prefix_trt_helper) != bool(args.prefix_trt_engines):
            raise ValueError("Prefix TRT helper and engine directory must be supplied together")
        if args.prefix_trt_helper:
            fn = lib.pi05_model_diagnostic_prefix_trt
            fn.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_uint32]
            check(
                fn(
                    handle,
                    str(args.prefix_trt_helper).encode(),
                    str(args.prefix_trt_engines).encode(),
                    args.prefix_trt_layer_mask,
                )
            )
        for path in args.case:
            fixture = {
                name: np.fromfile(path / filename, dtype=dtype)
                for name, filename, dtype in [
                    ("images", "images.f32", "<f4"),
                    ("tokens", "tokens.i32", "<i4"),
                    ("mask", "mask.u8", "u1"),
                    ("noise", "noise.f32", "<f4"),
                ]
            }
            if tuple(fixture[k].size for k in ("images", "tokens", "mask", "noise")) != (
                3 * 3 * 224 * 224,
                200,
                200,
                320,
            ):
                raise ValueError(f"Fixture dimensions differ: {path}")
            fixtures.append(fixture)

        expected_paths = list(args.case)
        if args.exercise_masked_input:
            changed = {key: value.copy() for key, value in fixtures[0].items()}
            changed["images"][2 * 3 * 224 * 224] = np.float32(0.314159)
            if np.array_equal(changed["images"], fixtures[0]["images"]):
                raise ValueError("Masked input mutation must change bytes")
            fixtures.append(changed)
            expected_paths.append(args.case[0])

        finite_reports = []

        def forward(fixture, sampled=False):
            noise = fixture["noise"].copy() if sampled else fixture["noise"]
            output = np.empty(320, dtype=np.float32)
            start = time.perf_counter_ns()
            if sampled:
                check(lib.pi05_model_sample_noise(handle, noise.ctypes.data, noise.size))
            check(
                lib.pi05_model_forward(
                    handle,
                    fixture["images"].ctypes.data,
                    fixture["images"].size,
                    fixture["tokens"].ctypes.data,
                    fixture["mask"].ctypes.data,
                    200,
                    noise.ctypes.data,
                    320,
                    output.ctypes.data,
                    320,
                )
            )
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if not np.isfinite(output).all():
                raise ValueError("Nonfinite normalized output")
            if args.check_prefix_finite and not sampled:
                fn = lib.pi05_model_diagnostic_prefix_finite
                fn.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.c_size_t]
                counts = (C.c_uint64 * 2)()
                check(fn(handle, counts, 2))
                finite_reports.append({"tensors": int(counts[0]), "elements": int(counts[1])})
            return output, elapsed

        text_contract = None
        if args.exercise_text_contract:
            lib.pi05_model_max_valid_text_tokens.restype = C.c_int
            capacity = int(lib.pi05_model_max_valid_text_tokens())
            if capacity != 32:
                raise ValueError(
                    "Text compaction contract probe requires the bounded 32-token profile"
                )

            def text_case(count, positions=None):
                fixture = {key: value.copy() for key, value in fixtures[0].items()}
                fixture["tokens"].fill(0)
                fixture["mask"].fill(0)
                positions = list(range(count)) if positions is None else positions
                for offset, position in enumerate(positions):
                    fixture["tokens"][position] = 2 + offset
                    fixture["mask"][position] = 1
                return fixture

            rejections = []

            def reject(count):
                rng = torch.cuda.get_rng_state().clone()
                try:
                    forward(text_case(count))
                except RuntimeError as exc:
                    if "maximum valid text tokens" not in str(exc):
                        raise
                else:
                    raise AssertionError("Oversize input was accepted")
                if not torch.equal(rng, torch.cuda.get_rng_state()):
                    raise AssertionError("Rejected input consumed GPU RNG state")
                rejections.append(count)

            # First reject on a fresh handle, then after graph creation.
            reject(33)
            anchor, _ = forward(fixtures[0])
            reject(200)
            again, _ = forward(fixtures[0])
            if not np.array_equal(anchor.view("u4"), again.view("u4")):
                raise AssertionError("Oversize rejection changed subsequent output")
            single, _ = forward(text_case(1))
            for position in range(200):
                actual, _ = forward(text_case(1, [position]))
                if not np.array_equal(single.view("u4"), actual.view("u4")):
                    raise AssertionError(f"Single valid token position changed output: {position}")
            for count in (0, 1, 31, 32):
                packed, _ = forward(text_case(count))
                spread = np.linspace(0, 199, count, dtype=int).tolist() if count else []
                holes, _ = forward(text_case(count, spread))
                if not np.array_equal(packed.view("u4"), holes.view("u4")):
                    raise AssertionError(f"Stable valid-token order changed output: {count}")
            changed = text_case(32)
            changed["tokens"][:32] += 53
            a, _ = forward(text_case(32))
            b, _ = forward(changed)
            a2, _ = forward(text_case(32))
            if not np.array_equal(a.view("u4"), a2.view("u4")):
                raise AssertionError("A-B-A failed with identical token mask")
            if np.array_equal(a.view("u4"), b.view("u4")):
                raise AssertionError(
                    "Changed valid IDs did not change actions; stale embedding suspected"
                )
            text_contract = {
                "capacity": capacity,
                "single_valid_positions": 200,
                "packed_holes_counts": [0, 1, 31, 32],
                "rejected_counts": rejections,
                "oversize_preserves_rng_and_model": True,
                "same_mask_changed_ids_aba": True,
                "all_comparisons_bitwise": True,
            }

        # A→B→A exercises changing image/token/mask contents and current KV.
        order = list(range(len(fixtures))) + [0]
        outputs = []
        for index in order:
            output, elapsed = forward(fixtures[index])
            outputs.append(output)
            expected = np.fromfile(expected_paths[index] / "expected.f32", dtype="<f4")
            if expected.shape != output.shape or not np.isfinite(expected).all():
                raise ValueError("Invalid expected normalized actions")
            records.append(
                {
                    "case": index,
                    "ms": elapsed,
                    "bit_mismatches": int(
                        np.count_nonzero(output.view("u4") != expected.view("u4"))
                    ),
                    "max_abs": float(np.max(np.abs(output - expected))),
                    "output_sha256": sha256(output.tobytes()).hexdigest(),
                }
            )
        np.save(args.out / "outputs.npy", np.stack(outputs))
        (args.out / "parity.json").write_text(json.dumps(records, indent=2) + "\n")
        if args.require_exact and any(r["bit_mismatches"] for r in records):
            raise RuntimeError(f"Fixed-input parity failed: {records}")
        vision_counts = None
        if hasattr(lib, "pi05_model_diagnostic_vision_counts"):
            counts = (C.c_uint64 * 3)()
            fn = lib.pi05_model_diagnostic_vision_counts
            fn.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.c_size_t]
            check(fn(handle, counts, 3))
            vision_counts = dict(
                zip(("executions", "cache_hits", "changed_third_recomputes"), counts)
            )
            if args.exercise_masked_input and args.masked_image_cache == 1:
                if counts[1] < 1 or counts[2] < 1:
                    raise RuntimeError(f"Cache reuse/fallback not exercised: {vision_counts}")
        layout_counts = None
        if hasattr(lib, "pi05_model_diagnostic_layout_counts"):
            counts = (C.c_uint64 * 2)()
            fn = lib.pi05_model_diagnostic_layout_counts
            fn.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.c_size_t]
            check(fn(handle, counts, 2))
            layout_counts = dict(zip(("preparations", "hits"), counts))
        for _ in range(args.warmups):
            forward(fixtures[0], sampled=True)
        if args.capture_cuda_profiler:
            torch.cuda.profiler.start()
        try:
            times = [forward(fixtures[0], sampled=True)[1] for _ in range(args.samples)]
        finally:
            if args.capture_cuda_profiler:
                torch.cuda.profiler.stop()
        np.save(args.out / "times-ms.npy", np.asarray(times))
        report = {
            "timestamp_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "scope": "native-model-ABI-diagnostic-not-HTTP",
            "gpu": torch.cuda.get_device_name(0),
            "boundary": "prepared CPU input, native sampled noise, model execution and CPU normalized output; Python ABI caller",
            "library_sha256": digest(args.library),
            "weights_sha256": digest(args.weights),
            "vision_sha256": digest(args.vision),
            "probe_sha256": digest(__file__),
            "vision_trt": (
                {
                    "helper_sha256": digest(args.vision_trt_helper),
                    "engine_sha256": digest(args.vision_trt_engine),
                }
                if args.vision_trt_helper
                else None
            ),
            "prefix_trt": (
                {
                    "helper_sha256": digest(args.prefix_trt_helper),
                    "layer_mask": args.prefix_trt_layer_mask,
                    "engines": {
                        str(i): digest(args.prefix_trt_engines / f"layer_{i:02}.engine")
                        for i in range(17)
                        if args.prefix_trt_layer_mask & (1 << i)
                    },
                }
                if args.prefix_trt_helper
                else None
            ),
            "case_files": [
                {p.name: digest(p) for p in case.iterdir() if p.is_file()} for case in args.case
            ],
            "mask_layout_cache": args.mask_layout_cache,
            "layout_counts_after_parity": layout_counts,
            "text_compaction_contract": text_contract,
            "physical_prefix_finite_checks": finite_reports,
            "prefix_graph": args.prefix_graph,
            "invariant_cache": args.invariant_cache,
            "startup_ms": startup_ms,
            "masked_image_cache": args.masked_image_cache,
            "gpu_prefix_assembly": args.gpu_prefix_assembly,
            "exercise_masked_input": args.exercise_masked_input,
            "capture_cuda_profiler": args.capture_cuda_profiler,
            "vision_counts_after_parity": vision_counts,
            "warmups": args.warmups,
            "samples": args.samples,
            "quantile_method": "numpy linear",
            "mean_ms": float(np.mean(times)),
            "p50_ms": float(np.quantile(times, 0.5)),
            "p99_ms": float(np.quantile(times, 0.99)),
            "parity": records,
            "quality_claim": False,
        }
        (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    **{k: report[k] for k in ("scope", "p50_ms", "p99_ms", "samples")},
                    "parity_cases": len(records),
                    "parity_bit_mismatches": sum(r["bit_mismatches"] for r in records),
                    "parity_max_abs": max(r["max_abs"] for r in records),
                }
            )
        )
    finally:
        check(lib.pi05_model_destroy(handle))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("library", "weights", "vision", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--case", type=Path, action="append", required=True)
    parser.add_argument("--mask-layout-cache", type=int, choices=[0, 1])
    parser.add_argument("--vision-trt-helper", type=Path)
    parser.add_argument("--vision-trt-engine", type=Path)
    parser.add_argument("--prefix-trt-helper", type=Path)
    parser.add_argument("--prefix-trt-engines", type=Path)
    parser.add_argument("--prefix-trt-layer-mask", type=int, default=(1 << 17) - 1)
    parser.add_argument("--prefix-graph", type=int, choices=[0, 1])
    parser.add_argument("--invariant-cache", type=int, choices=[0, 1])
    parser.add_argument("--masked-image-cache", type=int, choices=[0, 1])
    parser.add_argument("--gpu-prefix-assembly", type=int, choices=[0, 1])
    parser.add_argument("--exercise-masked-input", action="store_true")
    parser.add_argument("--exercise-text-contract", action="store_true")
    parser.add_argument("--check-prefix-finite", action="store_true")
    parser.add_argument("--capture-cuda-profiler", action="store_true")
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--require-exact", action="store_true")
    run(parser.parse_args())

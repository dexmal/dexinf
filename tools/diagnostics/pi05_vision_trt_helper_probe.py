"""Deserialize and enqueue the native PI0.5 vision TRT helper on real views."""

from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def digest(path: Path) -> str:
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


class Info(C.Structure):
    _fields_ = [
        ("abi_version", C.c_uint32),
        ("compiled_trt_major", C.c_int32),
        ("compiled_trt_minor", C.c_int32),
        ("compiled_trt_patch", C.c_int32),
        ("runtime_trt_version", C.c_int32),
        ("device_memory_bytes", C.c_size_t),
        ("input_elements", C.c_size_t),
        ("output_elements", C.c_size_t),
        ("input_name", C.c_char * 128),
        ("output_name", C.c_char * 128),
    ]


def run(args: argparse.Namespace) -> dict:
    import torch

    if not torch.cuda.is_available() or args.device != "cuda:0":
        raise ValueError("Run in an isolated container with the assigned GPU as cuda:0")
    library = C.CDLL(str(args.library.resolve(strict=True)))
    library.pi05_vision_trt_last_error.restype = C.c_char_p
    library.pi05_vision_trt_last_error.argtypes = [C.c_void_p]
    library.pi05_vision_trt_create.argtypes = [C.c_char_p, C.c_int, C.POINTER(C.c_void_p)]
    library.pi05_vision_trt_enqueue.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
    ]
    library.pi05_vision_trt_info.argtypes = [C.c_void_p, C.POINTER(Info), C.c_size_t]
    library.pi05_vision_trt_destroy.argtypes = [C.c_void_p]
    handle = C.c_void_p()

    def check(code: int, value=handle) -> None:
        if code:
            message = library.pi05_vision_trt_last_error(value)
            raise RuntimeError(message.decode() if message else f"TRT helper error {code}")

    check(
        library.pi05_vision_trt_create(
            str(args.engine.resolve(strict=True)).encode(), 0, C.byref(handle)
        ),
        None,
    )
    try:
        info = Info()
        check(library.pi05_vision_trt_info(handle, C.byref(info), C.sizeof(info)))
        if (
            info.abi_version != 1
            or info.input_elements != 2 * 3 * 224 * 224
            or info.output_elements != 2 * 256 * 2048
        ):
            raise ValueError("PI0.5 vision TRT helper info differs")
        with np.load(args.fixture, allow_pickle=False) as archive:
            images = [torch.from_numpy(archive[f"image_{index}"].copy()) for index in (0, 1)]
            expected = [
                torch.from_numpy(archive[f"output_{index}"].copy().view(np.int16)).view(
                    torch.bfloat16
                )
                for index in (0, 1)
            ]
        input_tensor = torch.cat(images).to("cuda:0", dtype=torch.float16).contiguous()
        output = torch.empty((2, 256, 2048), device="cuda:0", dtype=torch.float16)
        stream = torch.cuda.current_stream()

        def enqueue() -> None:
            check(
                library.pi05_vision_trt_enqueue(
                    handle,
                    input_tensor.data_ptr(),
                    input_tensor.numel(),
                    output.data_ptr(),
                    output.numel(),
                    stream.cuda_stream,
                )
            )

        for _ in range(args.warmups):
            enqueue()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(args.samples):
            start.record(stream)
            enqueue()
            end.record(stream)
            end.synchronize()
            times.append(start.elapsed_time(end))
        expected_tensor = torch.cat(expected).float()
        actual = output.float().cpu()
        difference = actual - expected_tensor
        report = {
            "created_at_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "scope": "pi05-vision-trt-native-helper-deserialize-enqueue",
            "library_sha256": digest(args.library),
            "engine_sha256": digest(args.engine),
            "fixture_sha256": digest(args.fixture),
            "gpu": torch.cuda.get_device_name(0),
            "probe_sha256": digest(Path(__file__).resolve()),
            "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
            "info": {
                "abi_version": info.abi_version,
                "compiled_trt": [
                    info.compiled_trt_major,
                    info.compiled_trt_minor,
                    info.compiled_trt_patch,
                ],
                "runtime_getInferLibVersion": info.runtime_trt_version,
                "device_memory_bytes": info.device_memory_bytes,
                "input_elements": info.input_elements,
                "output_elements": info.output_elements,
                "input_name": info.input_name.decode(),
                "output_name": info.output_name.decode(),
            },
            "comparison_to_frozen_bf16": {
                "mean_abs": float(difference.abs().mean()),
                "rmse": float(torch.sqrt(torch.mean(difference.square()))),
                "max_abs": float(difference.abs().max()),
            },
            "latency_ms": {
                "warmups": args.warmups,
                "samples": args.samples,
                "mean": float(np.mean(times)),
                "p50": float(np.quantile(times, 0.5)),
                "p99": float(np.quantile(times, 0.99)),
            },
            "output_sha256": sha256(output.cpu().numpy().tobytes()).hexdigest(),
            "quality_claim": False,
        }
    finally:
        check(library.pi05_vision_trt_destroy(handle))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "runtime_getInferLibVersion": report["info"]["runtime_getInferLibVersion"],
                "mean_ms": report["latency_ms"]["mean"],
                "max_abs": report["comparison_to_frozen_bf16"]["max_abs"],
            }
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("library", "engine", "fixture", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    run(parser.parse_args())

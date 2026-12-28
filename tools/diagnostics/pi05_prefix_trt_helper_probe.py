"""Compare one calibrated engine through TensorRT Python and the native helper."""

from __future__ import annotations

import argparse
import ctypes as C
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from tools.diagnostics.pi05_native_model_probe import digest


def main(args):
    import torch
    import tensorrt as trt
    from tools.diagnostics.pi05_vision_trt_probe import TrtRunner

    if args.out.exists():
        raise FileExistsError(args.out)
    with np.load(args.capture, allow_pickle=False) as data:
        a = torch.from_numpy(data["mlp_input"].copy()).view(torch.bfloat16)
    a = a.reshape(1, args.rows, 2048).cuda()
    b = -a
    output = torch.empty_like(a)
    alternate = torch.cuda.Stream()
    torch.cuda.synchronize()
    python = TrtRunner(torch, trt, args.engine)
    lib = C.CDLL(str(args.helper.resolve()))
    lib.pi05_prefix_trt_create.argtypes = [C.c_char_p, C.c_int, C.c_size_t, C.POINTER(C.c_void_p)]
    lib.pi05_prefix_trt_enqueue.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
    ]
    lib.pi05_prefix_trt_destroy.argtypes = [C.c_void_p]
    lib.pi05_prefix_trt_last_error.argtypes = [C.c_void_p]
    lib.pi05_prefix_trt_last_error.restype = C.c_char_p
    handle = C.c_void_p()

    def check(code):
        if code:
            raise RuntimeError(lib.pi05_prefix_trt_last_error(handle).decode())

    check(lib.pi05_prefix_trt_create(str(args.engine).encode(), 0, args.rows, C.byref(handle)))
    results = []
    try:
        # CUDA's null/default stream is valid, including after a pool-stream
        # call. The helper must retain and synchronize the actual previous one.
        for value, stream in ((a, 0), (b, alternate.cuda_stream), (a, 0)):
            expected = python(value).clone()
            torch.cuda.synchronize()
            check(
                lib.pi05_prefix_trt_enqueue(
                    handle,
                    value.data_ptr(),
                    value.numel(),
                    output.data_ptr(),
                    output.numel(),
                    stream,
                )
            )
            torch.cuda.synchronize()
            if not torch.isfinite(output).all() or not torch.equal(output, expected):
                raise AssertionError("Native helper differs from same-engine Python TensorRT")
            results.append({"stream": "default" if stream == 0 else "pool", "bitwise_equal": True})
        code = lib.pi05_prefix_trt_enqueue(
            handle, a.data_ptr(), a.numel() - 1, output.data_ptr(), output.numel(), 0
        )
        if not code:
            raise AssertionError("Wrong input size was accepted")
        rejection = lib.pi05_prefix_trt_last_error(handle).decode()
        check(
            lib.pi05_prefix_trt_enqueue(
                handle, a.data_ptr(), a.numel(), output.data_ptr(), output.numel(), 0
            )
        )
        torch.cuda.synchronize()
        if not torch.equal(output, expected):
            raise AssertionError("Rejected input damaged subsequent helper execution")
    finally:
        check(lib.pi05_prefix_trt_destroy(handle))
    report = {
        "timestamp_utc8": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "same-engine-prefix-trt-python-vs-native-helper",
        "rows": args.rows,
        "helper_sha256": digest(args.helper),
        "engine_sha256": digest(args.engine),
        "capture_sha256": digest(args.capture),
        "script_sha256": digest(Path(__file__)),
        "torch": torch.__version__,
        "tensorrt": trt.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "checks": results,
        "size_rejection": rejection,
        "post_rejection_bitwise_equal": True,
        "quality_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("helper", "engine", "capture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rows", type=int, choices=(544, 712, 968), required=True)
    main(parser.parse_args())

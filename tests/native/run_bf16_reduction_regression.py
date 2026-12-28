"""Run real native QKV and fixed-bias modulation regressions in CUDA Docker.

Fixtures come from an independently observed student, not synthesized expected
values. This is an operator regression and never writes model parity PASS.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dexinf.artifacts import file_record, read_json, utc8_now, write_json  # noqa: E402


def common_cublaslt_inputs(native):
    """Compiler flags, sources/libs and provenance for the common cuBLASLt owner.

    Inputs come from the SAME selected checkout and only when its
    dm05_cublaslt.h consumes the common owner; a frozen checkout predating it
    compiles unchanged and never borrows today's common sources.
    """
    header = (native / "include/dm05_cublaslt.h").read_text()
    if '"dexinf/cuda/cublaslt_handle.h"' not in header:
        return [], [], []
    owner = native.parent / "common/cuda"
    return (
        ["-I" + str(owner / "include")],
        # The owner enters/queries driver contexts: link libcuda explicitly.
        [str(owner / "src/cublaslt_handle.cpp"), "-L/usr/local/cuda/lib64/stubs", "-lcuda"],
        [
            owner / "include/dexinf/cuda/cublaslt_handle.h",
            owner / "include/dexinf/cuda/context.h",
            owner / "src/cublaslt_handle.cpp",
        ],
    )


def run(args):
    if args.out.exists():
        raise ValueError("Refusing to overwrite native regression evidence")
    args.out.mkdir(parents=True)
    source = args.source / "runtime/native/dm05"
    pack = args.bundle / "runtime/weights.dm05w"
    fixture = args.fixture
    recorded = read_json(fixture / "result.json")
    bundle = read_json(args.bundle / "manifest.json")
    if recorded["source_model_sha256"] != bundle["source"]["model_sha256"]:
        raise ValueError("QKV fixture belongs to another source model")
    expected = fixture / "padded_concat_bf16.bf16"
    if file_record(expected) != {
        key: recorded["variants"]["padded_concat_bf16"]["output"][key]
        for key in ("sha256", "size_bytes")
    }:
        raise ValueError("Independent Torch QKV fixture changed")
    input_path = fixture / "native_prenorm.bf16"
    if file_record(input_path) != recorded["native_prenorm"]:
        raise ValueError("Actual native prenorm fixture changed")
    binaries = {}
    builds = {}
    for name in ("cublaslt_gemm_smoke", "cublaslt_snapflow_modulation_smoke"):
        binary = args.out / name
        command = [
            "g++",
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-I" + str(source / "include"),
            "-I/usr/local/cuda/include",
            *common_cublaslt_inputs(source)[0],
            str(source / "tests" / (name + ".cpp")),
            str(source / "src/dm05_cublaslt.cpp"),
            *common_cublaslt_inputs(source)[1],
            str(args.library_dir / "libdm05_weight_pack.a"),
            "-L/usr/local/cuda/lib64",
            "-Wl,-rpath,/usr/local/cuda/lib64",
            "-lcublasLt",
            "-lcublas",
            "-lcudart",
            "-o",
            str(binary),
        ]
        process = subprocess.run(command, capture_output=True, text=True)
        builds[name] = {
            "command": command,
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
        write_json(args.out / "compilation.json", builds)
        if process.returncode:
            raise RuntimeError("Native regression compilation failed")
        binaries[name] = binary
    cases = {}
    qkv = [
        str(binaries["cublaslt_gemm_smoke"]),
        str(pack),
        "language.layers.0.attn.qkv.weight",
        str(input_path),
        str(expected),
        "896",
        "4096",
        "2560",
        "0",
    ]
    modulation = [
        str(binaries["cublaslt_snapflow_modulation_smoke"]),
        str(pack),
        str(args.golden / "adarms_cond.bf16"),
        str(args.golden),
    ]
    for name, command, autotune in (
        ("qkv_first_heuristic", qkv, "0"),
        ("qkv_autotune", qkv, "1"),
        ("existing_modulation", modulation, "1"),
    ):
        started = utc8_now()
        environment = {
            **os.environ,
            "DM05_CUBLASLT_AUTOTUNE": autotune,
            "DM05_CUBLASLT_AUTOTUNE_LOG": "1",
        }
        process = subprocess.run(command, env=environment, capture_output=True, text=True)
        passed = process.returncode == 0 and "mismatches=0/" in process.stdout
        cases[name] = {
            "command": command,
            "autotune": autotune == "1",
            "started_at_utc8": started,
            "finished_at_utc8": utc8_now(),
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
            "passed": passed,
        }
        print(name, passed, process.stdout, process.stderr, flush=True)
    record = {
        "schema_version": 1,
        "kind": "native_bf16_reduction_regression",
        "created_at_utc8": utc8_now(),
        "cases": cases,
        "status": "passed" if all(case["passed"] for case in cases.values()) else "failed",
        "source": file_record(source / "src/dm05_cublaslt.cpp"),
        **{"common_" + p.name: file_record(p) for p in common_cublaslt_inputs(source)[2]},
        "script": file_record(Path(__file__)),
        "binaries": {name: file_record(path) for name, path in binaries.items()},
        "bundle_manifest": file_record(args.bundle / "manifest.json"),
        "qkv_input": file_record(input_path),
        "qkv_expected": file_record(expected),
        "fixed_bias_regression": {
            name: file_record(args.golden / name)
            for name in (
                "adarms_cond.bf16",
                "input_modulations.bf16",
                "mlp_modulations.bf16",
                "final_modulation.bf16",
            )
        },
        "scope": "Actual native operator regression; entire model parity remains pending",
    }
    write_json(args.out / "result.json", record)
    if record["status"] != "passed":
        raise RuntimeError("Native BF16 reduction regression failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "library-dir", "bundle", "fixture", "golden", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

#!/usr/bin/env python3
"""Build isolated copies of the existing GEMM smoke with algorithm observation.

Only diagnostic copies are modified. Production runtime sources/bundles remain
unchanged. An optional reduction preference is tested only in these copies.
Run in the same CUDA image with one explicitly selected GPU.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dexinf.artifacts import file_record, utc8_now, write_json  # noqa: E402


def run(args):
    if args.out.exists():
        raise ValueError("Refusing to overwrite cuBLASLt diagnostic evidence")
    args.out.mkdir(parents=True)
    source = args.source / "runtime/native/dm05"
    original = source / "src/dm05_cublaslt.cpp"
    code = original.read_text()
    if "Fp32GemmPlan" in code:
        raise ValueError("Use the frozen ABI9 source to diagnose the existing ABI9 dump")
    report = """
    { int id=-1, split=-1, scheme=-1; std::size_t written=0;
      cublasLtMatmulAlgoConfigGetAttribute(&plan->algorithm_, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &written);
      cublasLtMatmulAlgoConfigGetAttribute(&plan->algorithm_, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &written);
      cublasLtMatmulAlgoConfigGetAttribute(&plan->algorithm_, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &scheme, sizeof(scheme), &written);
      std::fprintf(stderr, "DIAGNOSTIC selected id=%d split_k=%d reduction_scheme=%d\\n",id,split,scheme);
    }
    return plan;
"""
    code = code.replace("return plan;", report)
    marker = "  const bool preference_ok = CublasOk("
    if code.count(marker) != 1:
        raise ValueError("Frozen BF16 preference source shape differs")
    preference = """
  if (const char* text = std::getenv("DEXINF_DIAGNOSTIC_REDUCTION_MASK")) {
    const std::uint32_t mask = static_cast<std::uint32_t>(std::strtoul(text, nullptr, 10));
    if (!CublasOk(cublasLtMatmulPreferenceSetAttribute(preference,
          CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)),
          "diagnostic reduction preference", error)) return nullptr;
  }
"""
    code = code.replace(marker, preference + marker)
    observed_source = args.out / "observed_dm05_cublaslt.cpp"
    observed_source.write_text(code)
    smoke_source = source / "tests/cublaslt_gemm_smoke.cpp"
    smoke = smoke_source.read_text()
    marker = "  float max_abs = 0.0F;"
    if smoke.count(marker) != 1:
        raise ValueError("Frozen GEMM smoke source shape differs")
    smoke = smoke.replace(
        marker,
        """
  if (const char* path = std::getenv("DEXINF_DIAGNOSTIC_OUTPUT_PATH")) {
    std::ofstream dump(path, std::ios::binary);
    dump.write(reinterpret_cast<const char*>(actual.data()), actual.size()*sizeof(actual[0]));
    if (!dump) return 1;
  }
"""
        + marker,
    )
    smoke = "#include <cstdlib>\n" + smoke
    observed_smoke = args.out / "observed_gemm_smoke.cpp"
    observed_smoke.write_text(smoke)
    binary = args.out / "observed_gemm_smoke"
    common_includes, common_sources, common_libraries, common_dependencies = [], [], [], {}
    header = source / "include/dm05_cublaslt.h"
    if "dexinf/cuda/cublaslt_handle.h" in header.read_text():
        common = source.parent / "common/cuda"
        handle_source = common / "src/cublaslt_handle.cpp"
        handle_header = common / "include/dexinf/cuda/cublaslt_handle.h"
        context_header = common / "include/dexinf/cuda/context.h"
        # Bind dependencies from the selected checkout, never a current-tree
        # fallback while diagnosing an archived numerical implementation.
        for dependency in (header, handle_source, handle_header, context_header):
            common_dependencies[str(dependency)] = file_record(dependency)
        common_includes = ["-I" + str(common / "include")]
        common_sources = [str(handle_source)]
        common_libraries = ["-lcuda"]
    command = [
        "g++",
        "-std=c++20",
        "-O2",
        "-I" + str(source / "include"),
        *common_includes,
        "-I/usr/local/cuda/include",
        str(observed_smoke),
        str(observed_source),
        *common_sources,
        str(args.library_dir / "libdm05_weight_pack.a"),
        "-L/usr/local/cuda/lib64",
        "-Wl,-rpath,/usr/local/cuda/lib64",
        "-lcublasLt",
        "-lcublas",
        "-lcudart",
        *common_libraries,
        "-o",
        str(binary),
    ]
    compiled = subprocess.run(command, capture_output=True, text=True)
    (args.out / "compile.stdout.log").write_text(compiled.stdout)
    (args.out / "compile.stderr.log").write_text(compiled.stderr)
    if compiled.returncode:
        raise RuntimeError("Diagnostic smoke compilation failed; see compile.stderr.log")
    variants = {}
    for label, tune, reduction in (
        ("first_heuristic_default", "0", None),
        ("autotune_default", "1", None),
        ("first_heuristic_compute_reduction", "0", "2"),
        ("autotune_compute_reduction", "1", "2"),
        ("first_heuristic_no_split_reduction", "0", "0"),
        ("autotune_no_split_reduction", "1", "0"),
    ):
        output = args.out / (label + ".bf16")
        environment = dict(os.environ)
        environment.pop("DEXINF_DIAGNOSTIC_REDUCTION_MASK", None)
        environment.update(
            {
                "DM05_CUBLASLT_AUTOTUNE": tune,
                "DM05_CUBLASLT_AUTOTUNE_LOG": "1",
                "DEXINF_DIAGNOSTIC_OUTPUT_PATH": str(output),
            }
        )
        if reduction is not None:
            environment["DEXINF_DIAGNOSTIC_REDUCTION_MASK"] = reduction
        invocation = [
            str(binary),
            str(args.pack),
            "language.layers.0.attn.qkv.weight",
            str(args.input),
            str(args.expected),
            "896",
            "4096",
            "2560",
            "0",
        ]
        started = utc8_now()
        process = subprocess.run(invocation, env=environment, capture_output=True, text=True)
        variants[label] = {
            "started_at_utc8": started,
            "finished_at_utc8": utc8_now(),
            "autotune": tune == "1",
            "reduction_preference_mask": reduction,
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
            "output": file_record(output) if output.exists() else None,
        }
        print(label, process.returncode, process.stdout, process.stderr, flush=True)
    record = {
        "schema_version": 1,
        "kind": "isolated_native_qkv_reduction_diagnosis",
        "created_at_utc8": utc8_now(),
        "original_source": file_record(original),
        "original_smoke": file_record(smoke_source),
        "observed_source": file_record(observed_source),
        "observed_smoke": file_record(observed_smoke),
        "binary": file_record(binary),
        "compile_command": command,
        "shared_compile_dependencies": common_dependencies,
        "input": file_record(args.input),
        "expected": file_record(args.expected),
        "variants": variants,
        "production_runtime_modified": False,
        "scope": "Same existing BF16 GEMM implementation in a diagnostic copy; reduction masks affect only isolated calls; no model parity verdict",
    }
    write_json(args.out / "result.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "library-dir", "pack", "input", "expected", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

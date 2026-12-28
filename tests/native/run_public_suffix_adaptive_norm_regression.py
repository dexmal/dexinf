"""Production public suffix AdaRMSNorm regression on real and generated inputs.

Verify all 34 input modulator parameter pairs and the final pair against raw
checkpoint/pack bytes and captured modulations. M10 tests Robo weights at a
supported shape, and are not a LIBERO model evaluation.
"""

import argparse
import ctypes as C
import hashlib
import inspect
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
from opendm.constants.precision import BF16_MIXED_PRECISION_POLICY
from opendm.model.dm05.dm05_arch import DM05ActionExpert
import run_public_qkv_regression as common
from dexinf.artifacts import file_record, hash_file, read_json, utc8_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bundle", "model", "evidence", "expanded-reference", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    native = args.source / "runtime/native/dm05"
    wrapper = args.out / "wrapper.cu"
    wrapper.write_text("""#include "dm05_public_suffix_postnorm.h"
extern "C" int run(const void* x,const void* mod,void* y,size_t rows,void* stream) {
 return (int)dm05::PublicSuffixAdaptiveNorm(x,mod,y,rows,(cudaStream_t)stream);
}
""")
    aot_dir = args.source / "runtime/kernels/dm05/generated/sm89/robotwin2_suffix50"
    aot_files = sorted(aot_dir.glob("dm05_robotwin_suffix_*adarmsnorm*.c"))
    common.require(len(aot_files) == 4, "Actual embedded input/final AOT required")
    commands = [
        [
            "/usr/local/cuda/bin/nvcc",
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "--ftz=false",
            "-arch=sm_89",
            "-shared",
            "-Xcompiler=-fPIC",
            "-I" + str(native / "include"),
            str(wrapper),
            str(native / "src/dm05_public_suffix_postnorm.cu"),
            "-o",
            str(args.out / "production.so"),
        ],
        [
            "gcc",
            "-O2",
            "-shared",
            "-fPIC",
            "-include",
            "stdlib.h",
            "-I/usr/local/cuda/include",
            *map(str, aot_files),
            "-L/usr/local/cuda/lib64/stubs",
            "-lcuda",
            "-o",
            str(args.out / "aot.so"),
        ],
    ]
    compilation = []
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True)
        compilation.append(
            dict(
                command=command,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        )
        write_json(args.out / "compile.json", compilation)
        common.require(result.returncode == 0, "Production/AOT compile failed")
    api = C.CDLL(str(args.out / "production.so"))
    api.run.argtypes = [C.c_void_p] * 3 + [C.c_size_t, C.c_void_p]
    api.run.restype = C.c_int
    aot = C.CDLL(str(args.out / "aot.so"))
    old = {}
    for role in ("input", "final"):
        function = getattr(aot, f"dm05_robotwin_suffix_{role}_adarmsnorm_default")
        function.argtypes = [C.c_void_p] * 4
        function.restype = C.c_int
        old[role] = function
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    common.require(torch.cuda.device_count() == 1, "One GPU required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    manifest = read_json(args.bundle / "manifest.json")
    bundle_sha = hash_file(args.bundle / "manifest.json")
    side_path = args.bundle / "runtime/weights.json"
    common.require(
        file_record(side_path) == manifest["files"]["runtime/weights.json"],
        "Sidecar identity",
    )
    side = read_json(side_path)
    common.require(
        side["source_model_sha256"] == manifest["source"]["files"]["model.safetensors"]["sha256"],
        "Source model sidecar binding",
    )
    indexed = {x["name"]: x for x in side["tensors"]}
    modules, parameters = {}, {}
    keys = [f"input.{layer}" for layer in range(34)] + ["final"]
    with (
        safe_open(str(args.model / "model.safetensors"), framework="pt", device="cpu") as raw,
        (args.bundle / "runtime/weights.dm05w").open("rb") as pack,
    ):
        for role in keys:
            module = torch.nn.Linear(1024, 3072).cuda().bfloat16()
            for part in ("weight", "bias"):
                name = f"action.modulation.{role}.{part}"
                item = indexed[name]
                common.require(
                    item["dtype"] == "BF16" and len(item["sources"]) == 1,
                    "Source parameter layout",
                )
                tensor = raw.get_tensor(item["sources"][0]).contiguous()
                common.require(tensor.dtype == torch.bfloat16, "Raw BF16 parameter")
                packed = tensor.T.contiguous() if item["transform"] == "transpose_bf16" else tensor
                payload = common.bits(packed)
                common.require(
                    list(packed.shape) == item["shape"]
                    and hashlib.sha256(payload).hexdigest() == item["sha256"],
                    "Raw source/packed parameter identity",
                )
                pack.seek(item["offset"])
                common.require(pack.read(item["bytes"]) == payload, "Actual packed bytes")
                getattr(module, part).copy_(tensor.cuda())
                parameters[name] = item
            modules[role] = module
    expert = SimpleNamespace(precision_policy=BF16_MIXED_PRECISION_POLICY)
    norm = Gemma3RMSNorm(1024, eps=1e-6).cuda().bfloat16()
    retained, cached, observations = {}, {}, {}

    def reference(path, label):
        record = read_json(path / "reference.json")
        common.require(record["bundle_sha256"] == bundle_sha, "Reference bundle identity")
        boundaries = path / "case-000/boundaries"
        meta_path = boundaries / "boundaries.json"
        common.require(
            hash_file(meta_path) == record["cases"][0]["layer_boundaries"]["sha256"],
            "Retained boundaries metadata",
        )
        meta = read_json(meta_path)["tensors"]
        retained[label] = dict(
            reference=file_record(path / "reference.json"),
            boundaries=file_record(meta_path),
            tensors={},
        )

        def tensor(key):
            item = meta[key]
            file = boundaries / item["file"]
            common.require(
                item["dtype"] == "torch.bfloat16"
                and file_record(file) == {k: item[k] for k in ("sha256", "size_bytes")},
                "Actual observer tensor identity",
            )
            retained[label]["tensors"][key] = item
            return common.read_bf16(file, tuple(item["shape"])).cuda()

        return tensor

    for name in ("original880", "full896", "long907"):
        load = reference(args.evidence / name / "reference", name)
        cond = load("adarms_cond").reshape(1, 1024)
        dump = args.evidence / name / "native-dump"
        common.require(
            common.bits(cond) == (dump / "adarms_cond.bf16").read_bytes(),
            "Conditioning identity",
        )
        native_input = common.read_bf16(dump / "input_modulations.bf16", (34, 3072)).cuda()
        native_final = common.read_bf16(dump / "final_modulation.bf16", (3072,)).cuda()
        cached[name] = {}
        for role in keys:
            value = modules[role](cond).reshape(3072)
            actual = native_final if role == "final" else native_input[int(role.split(".")[1])]
            comparison = common.compare(value, actual)
            common.require(comparison["bit_mismatches"] == 0, "Source-derived modulation differs")
            cached[name][role] = value
            retained[name].setdefault("modulations", {})[role] = comparison
        retained[name]["native_modulation_files"] = {
            f: file_record(dump / f)
            for f in (
                "adarms_cond.bf16",
                "input_modulations.bf16",
                "final_modulation.bf16",
            )
        }
        observations[name] = dict(
            cond=cond,
            final_input=load("suffix_layer_33").reshape(50, 1024),
            final_output=load("suffix_final_hidden").reshape(50, 1024),
            layer0=load("suffix_layer_0").reshape(50, 1024),
        )
    expanded = reference(args.expanded_reference, "expanded880")
    layer4 = expanded("suffix_layer_4").reshape(50, 1024)
    native4 = common.read_bf16(
        args.evidence / "original880/native-dump/suffix_layer_4.bf16", (50, 1024)
    ).cuda()
    common.require(
        common.compare(layer4, native4)["bit_mismatches"] == 0,
        "Layer5 input is not exact",
    )
    native0 = common.read_bf16(
        args.evidence / "full896/native-dump/suffix_layer_0.bf16", (50, 1024)
    ).cuda()
    common.require(
        common.compare(observations["full896"]["layer0"], native0)["bit_mismatches"] == 0,
        "Layer1 input is not exact",
    )
    real_cases = [
        (
            "full896-layer1",
            "full896",
            "input.1",
            observations["full896"]["layer0"],
            None,
        ),
        ("original880-layer5", "original880", "input.5", layer4, None),
    ]
    real_cases += [
        (f"{name}-final", name, "final", item["final_input"], item["final_output"])
        for name, item in observations.items()
    ]
    generator = torch.Generator(device="cpu").manual_seed(20260916)
    specifications = real_cases + [
        (
            f"{role}-M{rows}",
            "original880",
            role,
            torch.randn((rows, 1024), generator=generator).bfloat16().cuda(),
            None,
        )
        for role in keys
        for rows in (10, 37, 50)
    ]
    cases = []
    for name, origin, role, original, observed in specifications:
        rows = original.shape[0]
        storage = [
            torch.full((rows * 1024 + 512,), 13 + i, dtype=torch.bfloat16, device="cuda")
            for i in range(2)
        ]
        x, y = [v[256:-256].reshape(rows, 1024) for v in storage]
        x.copy_(original)
        modulation = cached[origin][role]
        cond = observations[origin]["cond"]

        def oracle():
            value, _ = DM05ActionExpert._adaptive_rmsnorm(
                expert, norm, x.unsqueeze(0), cond, modules[role]
            )
            return value.reshape(rows, 1024)

        def launch():
            common.require(
                api.run(
                    x.data_ptr(),
                    modulation.data_ptr(),
                    y.data_ptr(),
                    rows,
                    stream.cuda_stream,
                )
                == 0,
                "Production launch",
            )

        before = [common.bits(t) for t in (x, modulation)]
        expected_value = oracle()
        if observed is not None:
            common.require(
                common.compare(expected_value, observed)["bit_mismatches"] == 0,
                "Pinned final AdaRMSNorm does not reproduce retained observer",
            )
        launch()
        stream.synchronize()
        direct = common.compare(y, expected_value)
        original_expected = expected_value.clone()
        untouched = before == [common.bits(t) for t in (x, modulation)]
        legacy = None
        if name in {v[0] for v in real_cases}:
            legacy_y = torch.empty_like(x)
            old_role = "final" if role == "final" else "input"
            common.require(
                old[old_role](
                    stream.cuda_stream,
                    x.data_ptr(),
                    modulation.data_ptr(),
                    legacy_y.data_ptr(),
                )
                == 0,
                "Actual AOT launch",
            )
            stream.synchronize()
            legacy = common.compare(legacy_y, expected_value)
        graph = torch.cuda.CUDAGraph()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        replay = []
        try:
            for iteration in range(3):
                x.copy_(original if iteration < 2 else original.roll(1, -1) + 0.125)
                expected_value = oracle()
                if iteration == 2:
                    common.require(
                        common.compare(expected_value, original_expected)["bit_mismatches"] > 0,
                        "Changed-input Graph control is vacuous",
                    )
                y.fill_(7)
                graph.replay()
                stream.synchronize()
                replay.append(
                    dict(
                        changed_input=iteration == 2,
                        changed_output_required=iteration == 2,
                        comparison=common.compare(y, expected_value),
                    )
                )
        finally:
            stream.synchronize()
            graph.reset()
        guards = all(
            bool(torch.all(v[:256] == 13 + i) and torch.all(v[-256:] == 13 + i))
            for i, v in enumerate(storage)
        )
        cases.append(
            dict(
                name=name,
                role=role,
                rows=rows,
                direct=direct,
                graph=replay,
                old_AOT_same_input=legacy,
                guards_untouched=guards,
                inputs_untouched=untouched,
            )
        )
        write_json(args.out / "partial.json", dict(cases=cases))
        print(name, direct["bit_mismatches"], flush=True)
    args_ = [x.data_ptr(), modulation.data_ptr(), y.data_ptr()]
    specs = []
    for i in range(3):
        for tag, pointer in (
            ("null", 0),
            ("odd", args_[i] + 1),
            ("overflow", 2**64 - 2),
        ):
            v = args_.copy()
            v[i] = pointer
            specs.append((f"{tag}_{i}", v, 50))
    for rows in (0, 1, 9, 11, 49, 51, 2**64 - 1):
        specs.append((f"rows_{rows}", args_.copy(), rows))
    for left, right in ((0, 1), (1, 0), (2, 0), (2, 1)):
        for offset in (0, 2):
            v = args_.copy()
            v[left] = args_[right] + offset
            specs.append((f"alias_{left}_{right}_{offset}", v, 50))
    watched = [*storage, *cached["original880"].values()]
    invalid = []
    for name, pointers, rows in specs:
        before = [common.bits(t) for t in watched]
        status = api.run(*pointers, rows, stream.cuda_stream)
        stream.synchronize()
        invalid.append(
            dict(
                name=name,
                rejected=status != 0,
                untouched=before == [common.bits(t) for t in watched],
            )
        )
    comparisons = [v for c in cases for v in [c["direct"]] + [g["comparison"] for g in c["graph"]]]
    passed = (
        all(v["bit_mismatches"] == 0 and v["max_abs"] == 0.0 for v in comparisons)
        and all(c["guards_untouched"] and c["inputs_untouched"] for c in cases)
        and all(c["rejected"] and c["untouched"] for c in invalid)
    )
    write_json(
        args.out / "result.json",
        dict(
            schema_version=1,
            created_at_utc8=utc8_now(),
            passed=passed,
            bundle_sha256=bundle_sha,
            source_model_declared_sha256=side["source_model_sha256"],
            source_parameter_scope="All 70 selected raw BF16 tensors match actual pack bytes and sidecar SHA; no redundant whole model-file hash in this operator test",
            parameters=parameters,
            retained=retained,
            cases=cases,
            invalid=invalid,
            compared_output_elements=sum(v["elements"] for v in comparisons),
            source_files={
                str(p.relative_to(args.source)): file_record(p)
                for p in [
                    native / "include/dm05_public_suffix_postnorm.h",
                    native / "src/dm05_public_suffix_postnorm.cu",
                    Path(__file__),
                ]
                + aot_files
            },
            oracle=dict(
                method=inspect.getsource(DM05ActionExpert._adaptive_rmsnorm),
                arch=file_record(inspect.getfile(DM05ActionExpert)),
                reduce_header=file_record(
                    Path(torch.__file__).parent / "include/ATen/native/cuda/Reduce.cuh"
                ),
            ),
            environment=dict(
                torch=torch.__version__,
                torch_git=torch.version.git_version,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),
            ),
            scope="Standalone production API, M10/50 and all input/final modulators; direct/Graph/input updates/guards. No whole-model or quality approval.",
        ),
    )
    common.require(passed, "Public suffix AdaRMSNorm regression failed; see result.json")
    print("PASS public suffix AdaRMSNorm", flush=True)


if __name__ == "__main__":
    main()

"""Real suffix norm/gated-residual CUDA regression; no full-model approval.

Use the actual public Gemma3 norm, retained observer tensors and original
checkpoint parameters. Verify all 34 norm/modulation parameter sets. M10 on
RoboTwin2 weights is shape coverage, not a LIBERO model evaluation.
"""

import argparse
import ctypes as C
import hashlib
import inspect
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
import run_public_qkv_regression as common
from dexinf.artifacts import file_record, hash_file, read_json, utc8_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bundle", "model", "evidence", "opendm-source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    native = args.source / "runtime/native/dm05"
    wrapper = args.out / "wrapper.cu"
    wrapper.write_text("""#include "dm05_public_suffix_postnorm.h"
extern "C" int attention(const void* a,const void* h,const void* g,const void* w,
 const void* mod,void* r,void* m,size_t rows,void* stream) {
 return (int)dm05::PublicSuffixPostAttentionNorm(a,h,g,w,mod,r,m,rows,(cudaStream_t)stream);
}
extern "C" int feedforward(const void* a,const void* h,const void* g,const void* w,
 void* y,size_t rows,void* stream) {
 return (int)dm05::PublicSuffixPostFeedForwardNorm(a,h,g,w,y,rows,(cudaStream_t)stream);
}
""")
    aot_root = args.source / "runtime/kernels/dm05/generated/sm89/robotwin2_suffix50"
    aot_files = sorted(aot_root.glob("dm05_robotwin_suffix_post_ffn_norm_residual*.c"))
    common.require(len(aot_files) == 2, "Actual embedded suffix post-FFN AOT missing")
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
    builds = []
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True)
        builds.append(
            dict(
                command=command,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        )
        write_json(args.out / "compilation.json", builds)
        common.require(result.returncode == 0, "CUDA/AOT compilation failed")
    api = C.CDLL(str(args.out / "production.so"))
    api.attention.argtypes = [C.c_void_p] * 7 + [C.c_size_t, C.c_void_p]
    api.attention.restype = C.c_int
    api.feedforward.argtypes = [C.c_void_p] * 5 + [C.c_size_t, C.c_void_p]
    api.feedforward.restype = C.c_int
    aot = C.CDLL(str(args.out / "aot.so"))
    old_ffn = aot.dm05_robotwin_suffix_post_ffn_norm_residual_default
    old_ffn.argtypes = [C.c_void_p] * 6
    old_ffn.restype = C.c_int

    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    common.require(torch.cuda.device_count() == 1, "Assign one GPU")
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
    model_sha = hash_file(args.model / "model.safetensors")
    common.require(
        model_sha
        == side["source_model_sha256"]
        == manifest["source"]["files"]["model.safetensors"]["sha256"],
        "Model identity",
    )
    pack_path = args.bundle / "runtime/weights.dm05w"
    common.require(
        file_record(pack_path) == manifest["files"]["runtime/weights.dm05w"],
        "Pack identity",
    )
    indexed = {r["name"]: r for r in side["tensors"]}

    real, retained = {}, {}
    for name in ("original880", "full896", "long907"):
        base = args.evidence / name
        reference = read_json(base / "reference/reference.json")
        common.require(reference["bundle_sha256"] == bundle_sha, "Observer bundle differs")
        ref_dir = base / "reference/case-000/boundaries"
        common.require(
            hash_file(ref_dir / "boundaries.json")
            == reference["cases"][0]["layer_boundaries"]["sha256"],
            "Observer metadata identity",
        )
        meta = read_json(ref_dir / "boundaries.json")["tensors"]
        selected = {}
        for key, shape in (
            ("adarms_cond", (1, 1024)),
            ("suffix_layer_-1", (50, 1024)),
            ("suffix_layer_0_attention_projection", (50, 1024)),
            ("suffix_layer_0_post_attention_residual", (50, 1024)),
            ("suffix_layer_0_mlp_input", (50, 1024)),
            ("suffix_layer_0_mlp_output", (50, 1024)),
            ("suffix_layer_0", (50, 1024)),
        ):
            rec = meta[key]
            path = ref_dir / rec["file"]
            common.require(
                rec["dtype"] == "torch.bfloat16" and file_record(path)["sha256"] == rec["sha256"],
                "Observed tensor identity",
            )
            selected[key] = common.read_bf16(path, shape)
        real[name] = selected
        native_dir = base / "native-dump"
        retained[name] = dict(
            reference=file_record(base / "reference/reference.json"),
            boundaries=file_record(ref_dir / "boundaries.json"),
            input_modulations=file_record(native_dir / "input_modulations.bf16"),
            mlp_modulations=file_record(native_dir / "mlp_modulations.bf16"),
        )
    condition = real["original880"]["adarms_cond"].cuda()
    for values in real.values():
        common.require(
            common.bits(values["adarms_cond"]) == common.bits(condition),
            "Cases have different conditioning; extend the proof explicitly",
        )
    caches, parameter_proof = [], []
    with (
        safe_open(str(args.model / "model.safetensors"), framework="pt", device="cpu") as model,
        pack_path.open("rb") as pack,
    ):
        for layer in range(34):
            values, records = {}, {}
            names = [
                f"action.layers.{layer}.{role}.weight"
                for role in ("post_attention_norm", "post_feedforward_norm")
            ]
            names += [
                f"action.modulation.{role}.{layer}.{part}"
                for role in ("input", "mlp")
                for part in ("weight", "bias")
            ]
            for name in names:
                rec = indexed[name]
                common.require(
                    rec["dtype"] == "BF16" and len(rec["sources"]) == 1,
                    "Packed dtype/sources",
                )
                original = model.get_tensor(rec["sources"][0]).contiguous()
                expected = (
                    original.T.contiguous() if rec["transform"] == "transpose_bf16" else original
                )
                pack.seek(rec["offset"])
                payload = pack.read(rec["bytes"])
                common.require(
                    list(expected.shape) == rec["shape"]
                    and hashlib.sha256(payload).hexdigest() == rec["sha256"]
                    and payload == common.bits(expected),
                    "Actual source/pack parameter bytes differ",
                )
                values[name] = original.cuda()
                records[name] = rec
            mods = {
                role: F.linear(
                    condition,
                    values[f"action.modulation.{role}.{layer}.weight"],
                    values[f"action.modulation.{role}.{layer}.bias"],
                ).reshape(3, 1024)
                for role in ("input", "mlp")
            }
            comparisons = {}
            for case in real:
                for role in ("input", "mlp"):
                    captured = common.read_bf16(
                        args.evidence / case / f"native-dump/{role}_modulations.bf16",
                        (34, 3072),
                    )[layer].reshape(3, 1024)
                    check = common.compare(mods[role], captured)
                    common.require(
                        check["bit_mismatches"] == 0,
                        "Actual source modulation differs from captured native",
                    )
                    comparisons[case + "/" + role] = check
            caches.append(
                dict(
                    post=values[f"action.layers.{layer}.post_attention_norm.weight"],
                    ffn=values[f"action.layers.{layer}.post_feedforward_norm.weight"],
                    gate=mods["input"][2].contiguous(),
                    mod=mods["mlp"].contiguous(),
                )
            )
            parameter_proof.append(
                dict(
                    layer=layer,
                    actual_source_pack_records=records,
                    actual_modulations=comparisons,
                )
            )
    del values, mods, original, expected, payload
    print("68 norms + 136 modulation parameters and captured values verified", flush=True)
    norm = Gemma3RMSNorm(1024, eps=1e-6).cuda().bfloat16()

    def oracle(a, h, f, fr, cached):
        norm.weight.copy_(cached["post"])
        r = h + norm(a) * cached["gate"]
        rf = r.float()
        m = rf * torch.rsqrt(rf.square().mean(-1, keepdim=True) + 1e-6)
        m = (m * (1.0 + cached["mod"][0].float()) + cached["mod"][1].float()).bfloat16()
        norm.weight.copy_(cached["ffn"])
        y = fr + norm(f) * cached["mod"][2]
        return r, m, y

    generator = torch.Generator(device="cpu").manual_seed(20260916)
    cases, legacy_checks = [], []
    specs = [(name, 50, 0) for name in real] + [
        (f"layer-{layer:02d}-M{rows}", rows, layer) for layer in range(34) for rows in (10, 37, 50)
    ]
    for name, rows, layer in specs:
        cached = caches[layer]
        if name in real:
            tensors = real[name]
            cpu = [
                tensors[k]
                for k in (
                    "suffix_layer_0_attention_projection",
                    "suffix_layer_-1",
                    "suffix_layer_0_mlp_output",
                    "suffix_layer_0_post_attention_residual",
                )
            ]
        else:
            cpu = [torch.randn((rows, 1024), generator=generator).bfloat16() for _ in range(4)]
        storage = [
            torch.full((rows * 1024 + 512,), 13 + i, dtype=torch.bfloat16, device="cuda")
            for i in range(7)
        ]
        a, h, f, fr, r, m, y = [t[256:-256].view(rows, 1024) for t in storage]
        for target, source in zip((a, h, f, fr), cpu):
            target.copy_(source)
        expected = oracle(a, h, f, fr, cached)

        def attention(inplace=False):
            common.require(
                api.attention(
                    a.data_ptr(),
                    h.data_ptr(),
                    cached["gate"].data_ptr(),
                    cached["post"].data_ptr(),
                    cached["mod"].data_ptr(),
                    (a if inplace else r).data_ptr(),
                    m.data_ptr(),
                    rows,
                    stream.cuda_stream,
                )
                == 0,
                "Public attention norm launch",
            )

        def feedforward():
            common.require(
                api.feedforward(
                    f.data_ptr(),
                    fr.data_ptr(),
                    cached["mod"][2].data_ptr(),
                    cached["ffn"].data_ptr(),
                    y.data_ptr(),
                    rows,
                    stream.cuda_stream,
                )
                == 0,
                "Public FFN norm launch",
            )

        def comparisons(residual, wanted):
            return {
                key: common.compare(value, ref)
                for key, value, ref in zip(
                    ("residual", "mlp_input", "ffn_output"), (residual, m, y), wanted
                )
            }

        before = tuple(common.bits(t) for t in (a, h, f, fr, *cached.values()))
        attention()
        feedforward()
        stream.synchronize()
        direct = comparisons(r, expected)
        inputs_untouched = before == tuple(common.bits(t) for t in (a, h, f, fr, *cached.values()))
        observer = None
        if name in real:
            observer = comparisons(
                r,
                [
                    real[name][key].cuda()
                    for key in (
                        "suffix_layer_0_post_attention_residual",
                        "suffix_layer_0_mlp_input",
                        "suffix_layer_0",
                    )
                ],
            )
            native_dir = args.evidence / name / "native-dump"
            old_mlp = common.read_bf16(
                native_dir / "suffix_layer_0_mlp_output.bf16", (50, 1024)
            ).cuda()
            old_residual = common.read_bf16(
                native_dir / "suffix_layer_0_post_attention_residual.bf16", (50, 1024)
            ).cuda()
            old_output = torch.empty_like(old_mlp)
            common.require(
                old_ffn(
                    stream.cuda_stream,
                    old_mlp.data_ptr(),
                    old_residual.data_ptr(),
                    cached["mod"][2].data_ptr(),
                    cached["ffn"].data_ptr(),
                    old_output.data_ptr(),
                )
                == 0,
                "Actual embedded FFN launch",
            )
            old_native = common.compare(
                old_output,
                common.read_bf16(native_dir / "suffix_layer_0.bf16", (50, 1024)),
            )
            common.require(
                old_ffn(
                    stream.cuda_stream,
                    f.data_ptr(),
                    fr.data_ptr(),
                    cached["mod"][2].data_ptr(),
                    cached["ffn"].data_ptr(),
                    old_output.data_ptr(),
                )
                == 0,
                "Same-reference-input embedded FFN launch",
            )
            norm.weight.copy_(cached["ffn"])
            unrounded = (fr.float() + norm(f).float() * cached["mod"][2].float()).bfloat16()
            legacy_checks.append(
                dict(
                    name=name,
                    actual_aot_reproduces_native=old_native,
                    aot_same_reference_input=common.compare(old_output, expected[2]),
                    unrounded_gate_formula_reproduces_aot=common.compare(unrounded, old_output),
                    native_files={
                        p.name: file_record(p)
                        for p in [
                            native_dir / "suffix_layer_0_mlp_output.bf16",
                            native_dir / "suffix_layer_0_post_attention_residual.bf16",
                            native_dir / "suffix_layer_0.bf16",
                        ]
                    },
                )
            )
        attention(True)
        stream.synchronize()
        inplace = comparisons(a, expected)
        a.copy_(cpu[0])
        graph = torch.cuda.CUDAGraph()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            attention(True)
            feedforward()
        replay = []
        try:
            for iteration in range(3):
                for target, source in zip((a, h, f, fr), cpu):
                    target.copy_(source if iteration < 2 else source * 0.5)
                wanted = oracle(a, h, f, fr, cached)
                m.fill_(7)
                y.fill_(7)
                graph.replay()
                stream.synchronize()
                replay.append(
                    dict(changed_input=iteration == 2, comparisons=comparisons(a, wanted))
                )
        finally:
            stream.synchronize()
            graph.reset()
        guards = all(
            bool(torch.all(t[:256] == 13 + i) and torch.all(t[-256:] == 13 + i))
            for i, t in enumerate(storage)
        )
        cases.append(
            dict(
                name=name,
                layer=layer,
                rows=rows,
                direct=direct,
                observer=observer,
                inplace=inplace,
                graph=replay,
                guards_untouched=guards,
                inputs_untouched=inputs_untouched,
            )
        )
        write_json(args.out / "partial.json", dict(cases=cases, legacy_checks=legacy_checks))
        print(name, {k: v["bit_mismatches"] for k, v in direct.items()}, flush=True)

    cached = caches[0]
    pointers = [
        a.data_ptr(),
        h.data_ptr(),
        cached["gate"].data_ptr(),
        cached["post"].data_ptr(),
        cached["mod"].data_ptr(),
        r.data_ptr(),
        m.data_ptr(),
    ]
    invalid = []
    specs = []
    for i in range(7):
        for label, offset in (("null", None), ("odd", 1)):
            args_ = pointers.copy()
            args_[i] = 0 if offset is None else args_[i] + offset
            specs.append((f"attention_{label}_{i}", args_, 50))
    specs += [(f"attention_bad_rows_{n}", pointers, n) for n in (0, 9, 11, 49, 51, 1024)]
    for out in (5, 6):
        for inp in range(5):
            for offset in (0, 2):
                if out == 5 and inp == 0 and offset == 0:
                    continue
                args_ = pointers.copy()
                args_[out] = pointers[inp] + offset
                specs.append((f"attention_alias_{out}_{inp}_{offset}", args_, 50))
    for offset in (0, 2):
        args_ = pointers.copy()
        args_[6] = pointers[5] + offset
        specs.append((f"attention_outputs_overlap_{offset}", args_, 50))
    for i in (0, 5):
        args_ = pointers.copy()
        args_[i] = 2 ** (C.sizeof(C.c_void_p) * 8) - 2
        specs.append((f"attention_wrapping_{i}", args_, 50))
    watched = [*storage, *cached.values()]
    for label, args_, rows in specs:
        before = tuple(common.bits(t) for t in watched)
        status = api.attention(*args_, rows, stream.cuda_stream)
        stream.synchronize()
        invalid.append(
            dict(
                name=label,
                rejected=status != 0,
                untouched=before == tuple(common.bits(t) for t in watched),
            )
        )
    pointers = [
        f.data_ptr(),
        fr.data_ptr(),
        cached["mod"][2].data_ptr(),
        cached["ffn"].data_ptr(),
        y.data_ptr(),
    ]
    specs = []
    for i in range(5):
        for label, offset in (("null", None), ("odd", 1)):
            args_ = pointers.copy()
            args_[i] = 0 if offset is None else args_[i] + offset
            specs.append((f"ffn_{label}_{i}", args_, 50))
    specs += [(f"ffn_bad_rows_{n}", pointers, n) for n in (0, 9, 11, 49, 51, 1024)]
    for inp in range(4):
        for offset in (0, 2):
            args_ = pointers.copy()
            args_[4] = pointers[inp] + offset
            specs.append((f"ffn_alias_{inp}_{offset}", args_, 50))
    for label, args_, rows in specs:
        before = tuple(common.bits(t) for t in watched)
        status = api.feedforward(*args_, rows, stream.cuda_stream)
        stream.synchronize()
        invalid.append(
            dict(
                name=label,
                rejected=status != 0,
                untouched=before == tuple(common.bits(t) for t in watched),
            )
        )
    comparisons_ = [
        v
        for c in cases
        for group in [c["direct"], c["inplace"]]
        + ([c["observer"]] if c["observer"] else [])
        + [g["comparisons"] for g in c["graph"]]
        for v in group.values()
    ]
    passed = (
        all(v["bit_mismatches"] == 0 and v["max_abs"] == 0.0 for v in comparisons_)
        and all(c["guards_untouched"] and c["inputs_untouched"] for c in cases)
        and all(v["rejected"] and v["untouched"] for v in invalid)
        and all(
            c["actual_aot_reproduces_native"]["bit_mismatches"] == 0
            and c["unrounded_gate_formula_reproduces_aot"]["bit_mismatches"] == 0
            for c in legacy_checks
        )
    )
    write_json(
        args.out / "result.json",
        dict(
            schema_version=1,
            created_at_utc8=utc8_now(),
            passed=passed,
            source_model_sha256=model_sha,
            bundle_manifest_sha256=bundle_sha,
            parameter_proof=parameter_proof,
            retained_observer_identity=retained,
            cases=cases,
            old_postffn_aot=legacy_checks,
            invalid=invalid,
            compared_boundary_elements=sum(v["elements"] for v in comparisons_),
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
                torch_reduce_header=file_record(
                    Path(torch.__file__).parent / "include/ATen/native/cuda/Reduce.cuh"
                ),
                mean_reduction="M10: 64 lanes/four accumulators, two halves combined before warp-down; M50: 32 lanes/four accumulators",
                gemma3_norm_source=inspect.getsource(Gemma3RMSNorm),
                gemma3_file=file_record(inspect.getfile(Gemma3RMSNorm)),
                pinned_opendm_arch=file_record(
                    args.opendm_source / "opendm/model/dm05/dm05_arch.py"
                ),
                adaptive_formula="r.float()*rsqrt(mean(square(r.float()))+1e-6); multiply (1+scale.float()), add shift.float(), cast BF16",
            ),
            environment=dict(
                torch=torch.__version__,
                torch_git=torch.version.git_version,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),
            ),
            scope="Production operators, 34 actual norm/modulation parameter sets, M10/50, exact attention in-place plus Graph/content updates. M10 is Robo weight shape coverage. No whole-model or latency approval.",
        ),
    )
    common.require(passed, "Public suffix postnorm regression failed; see result.json")
    print("PASS public suffix post-attention and post-FFN operators", flush=True)


if __name__ == "__main__":
    main()

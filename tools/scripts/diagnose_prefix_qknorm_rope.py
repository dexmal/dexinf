#!/usr/bin/env python3
"""Inject observed prefix QKV into actual AOT, HF and isolated rounding variants.

This bounded diagnostic never modifies runtime kernels or existing evidence.
Only layer zero of the recorded 880-token, b896 public Robo request is covered.
"""

import argparse
import ctypes
import hashlib
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
import textwrap

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
from dexinf.artifacts import file_record, read_json, utc8_now, write_json  # noqa: E402
from tools.scripts.compare_snapflow_reference import error_stats, read_bf16  # noqa: E402
from tools.scripts.export_opendm_reference import export_tensor  # noqa: E402


def run(args):
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers.models.gemma3.modeling_gemma3 import (
        Gemma3RMSNorm,
        Gemma3RotaryEmbedding,
        Gemma3TextConfig,
        apply_rotary_pos_emb,
    )
    from opendm.infer.dm05_bigkernel import _qkv_qknorm_rope_split_kernel

    if args.out.exists():
        raise ValueError("Refusing to overwrite a QK/RoPE diagnosis")
    args.out.mkdir(parents=True)
    reference = args.reference / "case-000"
    case = read_json(reference / "case.json")
    length, bucket = case["prefix_len"], case["native_bucket"]
    if (length, bucket) != (880, 896):
        raise ValueError("This diagnosis requires the recorded 880-token/b896 case")
    records = read_json(reference / "boundaries/boundaries.json")["tensors"]

    def tensor(path, shape):
        bits, _ = read_bf16(path, shape)
        return torch.from_numpy(bits.copy()).view(torch.bfloat16).to(args.device)

    def observed(name):
        record = records[name]
        path = reference / "boundaries" / record["file"]
        if file_record(path)["sha256"] != record["sha256"]:
            raise ValueError("Observed boundary hash mismatch")
        return tensor(path, record["shape"])

    def stats(value, expected):
        a, b = value.detach().cpu().contiguous(), expected.detach().cpu().contiguous()
        return {
            **error_stats(a.float().numpy(), b.float().numpy()),
            "bf16_bit_mismatches": int(
                torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16))
            ),
        }

    qkv = tensor(args.native_dump / "prefix_layer_0_qkv.bf16", (bucket, 4096))
    if not torch.equal(
        qkv[:length].view(torch.int16),
        observed("prefix_layer_0_qkv")[0].view(torch.int16),
    ):
        raise ValueError("This is not a same-QKV injection")
    expected = {name: observed("prefix_layer_0_" + name) for name in ("query", "key", "value")}
    native = {
        name: tensor(
            args.native_dump / ("prefix_layer_0_" + name + ".bf16"),
            (1, heads, bucket, 256),
        )
        for name, heads in (("query", 8), ("key", 4), ("value", 4))
    }
    config = read_json(args.model / "config.json")["vlm_config"]["text_config"]
    if (
        config["head_dim"] != 256
        or config["rms_norm_eps"] != 1e-6
        or config["layer_types"][0] != "sliding_attention"
    ):
        raise ValueError("Unsupported prefix layer-zero norm/rope config")
    if config["rope_parameters"]["sliding_attention"] != {
        "rope_theta": 10000.0,
        "rope_type": "default",
    }:
        raise ValueError("This test assumes public sliding RoPE theta=10000, scale=1")
    sidecar = read_json(args.bundle / "runtime/weights.json")
    source_weights, weight_records = [], {}
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as stream:
        for letter in "qk":
            name = f"model.vlm.model.language_model.layers.0.self_attn.{letter}_norm.weight"
            weight = stream.get_tensor(name).contiguous()
            if weight.dtype != torch.bfloat16 or tuple(weight.shape) != (256,):
                raise ValueError("Unexpected source Q/K norm shape/dtype")
            payload = weight.view(torch.uint8).numpy().tobytes()
            packed = next(
                r
                for r in sidecar["tensors"]
                if r["name"] == f"language.layers.0.attn.{letter}_norm.weight"
            )
            with (args.bundle / "runtime/weights.dm05w").open("rb") as file:
                file.seek(packed["offset"])
                actual = file.read(packed["bytes"])
            if actual != payload or hashlib.sha256(actual).hexdigest() != packed["sha256"]:
                raise ValueError("Actual pack/source QK norm mismatch")
            weight_records[name] = {
                "shape": [256],
                "sha256": hashlib.sha256(payload).hexdigest(),
                "packed_record": packed,
            }
            source_weights.append(weight.to(args.device))
    q_weight, k_weight = source_weights

    # Compile the committed embedded cubin wrapper, without rebuilding its kernel.
    aot = args.source / "runtime/kernels/dm05/generated/sm89/dm05_bundle_v1/b896"
    c_sources = sorted(aot.glob("dm05_prefix_qkv_qknorm_rope_b896*.c"))
    if len(c_sources) != 2:
        raise ValueError("Expected one embedded cubin and its linked launcher")
    command = [
        "cc",
        "-shared",
        "-fPIC",
        "-include",
        "stdlib.h",
        "-I/usr/local/cuda/include",
        *map(str, c_sources),
        "-L/usr/local/cuda/lib64/stubs",
        "-lcuda",
        "-o",
        str(args.out / "aot.so"),
    ]
    subprocess.run(command, check=True)
    library = ctypes.CDLL(str(args.out / "aot.so"))
    launch = library.dm05_prefix_qkv_qknorm_rope_b896_default
    launch.argtypes = [ctypes.c_void_p] + [ctypes.c_uint64] * 8
    launch.restype = ctypes.c_int

    # Extract the unchanged production CPU table implementation for native cos/sin.
    runtime_path = args.source / "runtime/native/dm05/src/dm05_runtime.cpp"
    runtime_text = runtime_path.read_text()
    excerpt = runtime_text[
        runtime_text.index("std::uint16_t FloatToBfloat16") : runtime_text.index(
            "std::vector<std::uint16_t> GatherRope"
        )
    ]
    wrapper = (
        "#include <cstdint>\n#include <cstring>\n#include <vector>\n#include <cmath>\nconstexpr std::size_t kHeadDimension=256;\n"
        + excerpt
        + '\nextern "C" void native_rope(const std::int64_t* p, std::size_t n, bool cosine, std::uint16_t* out) { const auto values=BuildRope(std::vector<std::int64_t>(p,p+n),10000.0F,1.0F,cosine); std::memcpy(out,values.data(),values.size()*2); }\n'
    )
    wrapper += '\nextern "C" void native_inverse(float* out) { for (int d=0; d<128; ++d) out[d]=1.0F / std::pow(10000.0F,static_cast<float>(2*d)/256.0F); }\n'
    (args.out / "rope.cpp").write_text(wrapper)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(args.out / "rope.cpp"),
            "-o",
            str(args.out / "rope.so"),
        ],
        check=True,
    )
    rope_lib = ctypes.CDLL(str(args.out / "rope.so"))
    rope_lib.native_rope.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_bool,
        ctypes.c_void_p,
    ]
    rope_lib.native_rope.restype = None
    mask = np.load(reference / "attention_mask.npy", allow_pickle=False).reshape(-1)
    positions = np.maximum(np.cumsum(mask.astype(np.int64)) - 1, 0)
    positions = np.pad(positions, (0, bucket - length), mode="edge").astype(np.int64)
    native_rope = []
    for cosine in (True, False):
        bits = np.empty((1, bucket, 256), dtype=np.uint16)
        rope_lib.native_rope(positions.ctypes.data, bucket, cosine, bits.ctypes.data)
        native_rope.append(torch.from_numpy(bits).view(torch.bfloat16).to(args.device))
    rope = Gemma3RotaryEmbedding(Gemma3TextConfig(**config)).to(args.device)
    position_tensor = torch.from_numpy(positions.copy()).to(args.device)[None]
    public_rope = rope(qkv, position_tensor, layer_type="sliding_attention")
    native_inverse = np.empty(128, dtype=np.float32)
    rope_lib.native_inverse.argtypes = [ctypes.c_void_p]
    rope_lib.native_inverse.restype = None
    rope_lib.native_inverse(native_inverse.ctypes.data)
    actual_inverse = rope.sliding_attention_inv_freq.cpu().numpy()
    inverse_stats = {
        **error_stats(native_inverse, actual_inverse),
        "float32_bit_mismatches": int(
            np.count_nonzero(native_inverse.view(np.uint32) != actual_inverse.view(np.uint32))
        ),
    }
    freq = (
        torch.from_numpy(native_inverse.copy()).to(args.device)[None, None, :]
        * position_tensor[:, :, None].float()
    )
    emb = torch.cat((freq, freq), dim=-1)
    native_inverse_gpu_trig = (
        emb.cos().to(torch.bfloat16),
        emb.sin().to(torch.bfloat16),
    )
    gpu_initialized_rope = Gemma3RotaryEmbedding(Gemma3TextConfig(**config), device=args.device)(
        qkv, position_tensor, layer_type="sliding_attention"
    )

    def aot_run(cos, sin):
        values = [
            torch.empty((1, heads, bucket, 256), device=args.device, dtype=torch.bfloat16)
            for heads in (8, 4, 4)
        ]
        status = launch(
            torch.cuda.current_stream().cuda_stream,
            *(t.data_ptr() for t in (qkv, q_weight, k_weight, cos, sin, *values)),
        )
        if status:
            raise RuntimeError(f"Actual AOT injection returned CUDA status {status}")
        torch.cuda.synchronize()
        return dict(zip(("query", "key", "value"), values))

    variants = {}

    def record(name, values):
        variants[name] = {}
        for key, value in values.items():
            variants[name][key] = {
                "vs_reference": stats(value[:, :, :length], expected[key]),
                "vs_native": stats(value[:, :, :length], native[key][:, :, :length]),
                "output": export_tensor(args.out / (name + "_" + key + ".bf16"), value),
            }

    with torch.inference_mode():
        actual_aot = aot_run(*native_rope)
        record("actual_aot_native_rope", actual_aot)
        if any(
            variants["actual_aot_native_rope"][k]["vs_native"]["bf16_bit_mismatches"]
            for k in native
        ):
            raise ValueError("Isolated AOT/native-table injection does not reproduce native dump")
        record("actual_aot_public_rope", aot_run(*public_rope))
        split = qkv.reshape(1, bucket, 16, 256)
        raw_q, raw_k = (
            split[:, :, :8].transpose(1, 2),
            split[:, :, 8:12].transpose(1, 2),
        )
        norms = []
        for raw, weight in ((raw_q, q_weight), (raw_k, k_weight)):
            norm = Gemma3RMSNorm(256, eps=config["rms_norm_eps"]).to(
                args.device, dtype=torch.bfloat16
            )
            norm.weight.copy_(weight)
            norms.append(norm(raw))
        identity = aot_run(torch.ones_like(native_rope[0]), torch.zeros_like(native_rope[1]))
        norm_results = {
            name: stats(identity[name], value) for name, value in zip(("query", "key"), norms)
        }
        # HF projects Q and K into separate contiguous tensors, normalizes in
        # [batch, sequence, heads, dim], and only then transposes head/sequence.
        # Preserve that exact layout/length when reconstructing the public op.
        exact_norms = []
        for begin, heads, weight in ((0, 8, q_weight), (2048, 4, k_weight)):
            raw = (
                qkv[:length, begin : begin + heads * 256]
                .contiguous()
                .reshape(1, length, heads, 256)
            )
            norm = Gemma3RMSNorm(256, eps=config["rms_norm_eps"]).to(
                args.device, dtype=torch.bfloat16
            )
            norm.weight.copy_(weight)
            exact_norms.append(norm(raw).transpose(1, 2))
        norm_results["same_public_layout"] = {
            name: stats(identity[name][:, :, :length], value)
            for name, value in zip(("query", "key"), exact_norms)
        }
        for label, pair in (
            ("public_cpu_initialized_rope", public_rope),
            ("gpu_initialized_rope", gpu_initialized_rope),
            ("native_rope", native_rope),
            ("native_inverse_gpu_trig", native_inverse_gpu_trig),
        ):
            values = apply_rotary_pos_emb(*exact_norms, *(t[:, :length] for t in pair))
            record("hf_exact_layout_" + label, dict(zip(("query", "key"), values)))
        for name, value in zip(("query", "key"), norms):
            export_tensor(args.out / ("public_normalized_" + name + ".bf16"), value)
            export_tensor(args.out / ("aot_normalized_" + name + ".bf16"), identity[name])
        for label, pair in (("public_rope", public_rope), ("native_rope", native_rope)):
            values = apply_rotary_pos_emb(*norms, *pair)
            record("hf_norm_hf_rotation_" + label, dict(zip(("query", "key"), values)))

        # Experimental JIT variants differ only at explicit cast boundaries.
        kernel_text = textwrap.dedent(inspect.getsource(_qkv_qknorm_rope_split_kernel.fn))
        kernel_text = kernel_text.replace(
            "def _qkv_qknorm_rope_split_kernel(", "def diagnostic_kernel(", 1
        )
        kernel_text = kernel_text.replace(
            "    BLOCK_D: tl.constexpr,",
            "    BLOCK_D: tl.constexpr,\n    ROUND_NORM: tl.constexpr,\n    ROUND_PRODUCTS: tl.constexpr,\n    TORCH_REDUCE: tl.constexpr,",
            1,
        )
        marker = "            rot = tl.where(dim_offsets < half_dim, -rot, rot)"
        if marker not in kernel_text:
            raise ValueError("Unrecognized upstream rotation source")
        kernel_text = kernel_text.replace(
            marker,
            "            if ROUND_NORM:\n                val = val.to(tl.bfloat16).to(tl.float32)\n                rot = rot.to(tl.bfloat16).to(tl.float32)\n"
            + marker,
            1,
        )
        kernel_text = kernel_text.replace(
            "            out = val * cos + rot * sin",
            "            left = val * cos\n            right = rot * sin\n            if ROUND_PRODUCTS:\n                left = left.to(tl.bfloat16).to(tl.float32)\n                right = right.to(tl.bfloat16).to(tl.float32)\n            out = left + right",
            1,
        )
        rms_marker = "            rms = tl.rsqrt(tl.sum(raw * raw) / head_dim + eps)"
        replacement = """            if TORCH_REDUCE:
                lane = tl.arange(0, 32)
                a0 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4).to(tl.float32)
                b0 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4 + 128).to(tl.float32)
                a1 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4 + 1).to(tl.float32)
                b1 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4 + 129).to(tl.float32)
                a2 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4 + 2).to(tl.float32)
                b2 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4 + 130).to(tl.float32)
                a3 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4 + 3).to(tl.float32)
                b3 = tl.load(qkv_ptr + row * total_qkv + head_offset + lane * 4 + 131).to(tl.float32)
                partial = ((a0*a0 + b0*b0) + (a1*a1 + b1*b1)) + (a2*a2 + b2*b2)
                partial = partial + (a3*a3 + b3*b3)
                rms = tl.rsqrt(tl.sum(partial) / head_dim + eps)
            else:
                rms = tl.rsqrt(tl.sum(raw * raw) / head_dim + eps)"""
        if rms_marker not in kernel_text:
            raise ValueError("Unrecognized upstream RMS source")
        kernel_text = kernel_text.replace(rms_marker, replacement, 1)
        jit_path = args.out / "rounding_variants.py"
        jit_path.write_text("import triton\nimport triton.language as tl\n" + kernel_text)
        spec = importlib.util.spec_from_file_location("qk_rounding_variants", jit_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        for label, pair in (("public_rope", public_rope), ("native_rope", native_rope)):
            for round_norm, round_products in (
                (False, False),
                (True, False),
                (True, True),
            ):
                for fma, torch_reduce in ((False, False), (True, False), (False, True)):
                    name = f"triton_norm{int(round_norm)}_products{int(round_products)}_fma{int(fma)}_torchreduce{int(torch_reduce)}_{label}"
                    values = [torch.empty_like(native[k]) for k in ("query", "key", "value")]
                    module.diagnostic_kernel[(bucket,)](
                        qkv,
                        q_weight,
                        k_weight,
                        *pair,
                        *values,
                        bucket,
                        1,
                        bucket,
                        256,
                        8,
                        4,
                        4096,
                        1e-6,
                        256,
                        round_norm,
                        round_products,
                        torch_reduce,
                        num_warps=8,
                        num_stages=3,
                        enable_fp_fusion=fma,
                    )
                    torch.cuda.synchronize()
                    record(name, dict(zip(("query", "key", "value"), values)))

    for label, pair in (("native", native_rope), ("public", public_rope)):
        for key, value in zip(("cos", "sin"), pair):
            export_tensor(args.out / (label + "_" + key + ".bf16"), value)
    result = {
        "schema_version": 1,
        "kind": "prefix_qknorm_rope_same_input_gpu_injection",
        "created_at_utc8": utc8_now(),
        "bundle_sha256": read_json(args.reference / "reference.json")["bundle_sha256"],
        "same_qkv_bits": True,
        "actual_aot_reproduces_native_bits": True,
        "norm_aot_identity_rotation_vs_hf": norm_results,
        "rope_tables": {
            key: stats(a[:, :length], b[:, :length])
            for key, a, b in zip(("cos", "sin"), native_rope, public_rope)
        },
        "native_vs_actual_hf_inverse_frequency": inverse_stats,
        "rope_cpu_vs_gpu_initialization": {
            key: stats(a[:, :length], b[:, :length])
            for key, a, b in zip(("cos", "sin"), public_rope, gpu_initialized_rope)
        },
        "weights": weight_records,
        "variants": variants,
        "inputs": {
            "reference": file_record(args.reference / "reference.json"),
            "boundaries": file_record(reference / "boundaries/boundaries.json"),
            "native_qkv": file_record(args.native_dump / "prefix_layer_0_qkv.bf16"),
            "config": file_record(args.model / "config.json"),
        },
        "source": {
            "runtime": file_record(runtime_path),
            "aot": {p.name: file_record(p) for p in c_sources},
            "script": file_record(Path(__file__)),
            "generated_jit": file_record(jit_path),
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "aot_compile_command": command,
        },
        "scope": "Only actual prefix0 QK norm/rotation; no runtime change, full-model pass, quality or timing claim",
    }
    write_json(args.out / "result.json", result)
    print("inverse_freq", inverse_stats, flush=True)
    print("norm", norm_results, flush=True)
    print("rope", result["rope_tables"], flush=True)
    for name, values in variants.items():
        print(
            name,
            {key: value["vs_reference"]["bf16_bit_mismatches"] for key, value in values.items()},
            flush=True,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bundle", "reference", "native-dump", "source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())

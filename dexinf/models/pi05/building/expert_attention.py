"""Build Pi05-specialized DM05-style attention tiles as embedded SM110 cubins.

Triton is a build dependency only. Serving launches the embedded code from C++.
"""

from __future__ import annotations

import argparse
import hashlib
from dexinf.artifacts import hash_file
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def qk(Q, PK, SK, O, P: tl.constexpr, BN: tl.constexpr):
    # Pi05 has one KV head shared by all eight Q heads. Flatten token/head
    # into 80 rows: five full M16 tiles instead of eight partly empty tiles.
    row_tile, tile = tl.program_id(0), tl.program_id(1)
    m = row_tile * 16 + tl.arange(0, 16)
    n = tile * BN + tl.arange(0, BN)
    d = tl.arange(0, 256)
    q = tl.load(Q + m[:, None] * 256 + d[None, :], m[:, None] < 80, 0)
    pk = tl.load(PK + n[:, None] * 256 + d[None, :], n[:, None] < P, 0)
    sk = tl.load(
        SK + (n[:, None] - P) * 256 + d[None, :], (n[:, None] >= P) & (n[:, None] < P + 10), 0
    )
    k = tl.where(n[:, None] < P, pk, sk)
    logits = tl.dot(q, tl.trans(k))
    tl.store(
        O + m[:, None] * (P + 10) + n[None, :],
        logits.to(tl.bfloat16),
        (m[:, None] < 80) & (n[None, :] < P + 10),
    )


@triton.jit
def av(A, PV, SV, O, S, P: tl.constexpr, QUANT: tl.constexpr, BK: tl.constexpr):
    row_tile, group = tl.program_id(0), tl.program_id(1)
    m = row_tile * 16 + tl.arange(0, 16)
    d = group * 64 + tl.arange(0, 64)
    kk = tl.arange(0, BK)
    acc = tl.zeros((16, 64), tl.float32)
    for start in range(tl.cdiv(P + 10, BK)):
        k = start * BK + kk
        a = tl.load(
            A + m[:, None] * (P + 10) + k[None, :], (m[:, None] < 80) & (k[None, :] < P + 10), 0
        )
        pv = tl.load(PV + k[:, None] * 256 + d[None, :], k[:, None] < P, 0)
        sv = tl.load(
            SV + (k[:, None] - P) * 256 + d[None, :], (k[:, None] >= P) & (k[:, None] < P + 10), 0
        )
        value = tl.where(k[:, None] < P, pv, sv)
        acc = tl.dot(a, value, acc)
    # Pi05 rounds context to BF16 before the output projection's INT8 pack.
    rounded = acc.to(tl.bfloat16)
    offsets = m[:, None] * 256 + d[None, :]
    if QUANT:
        values = rounded.to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(values), 1) * (1.0 / 127.0), 1.0e-8)
        divided = tl.inline_asm_elementwise(
            "div.approx.ftz.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[values, scale[:, None]],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        code = tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[divided],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        tl.store(O + offsets, tl.minimum(127, tl.maximum(-127, code)).to(tl.int8), m[:, None] < 80)
        tl.store(S + m * 4 + group, scale, m < 80)
    else:
        tl.store(O + offsets, rounded, m[:, None] < 80)


def build(out: Path, prefix: int, *, nvcc: str = "nvcc") -> dict:
    if prefix not in (968, 522):
        raise ValueError("PI0.5 Thor attention requires a 968- or 522-token bucket")
    qk_tile, av_tile, pointer_alignment = 64, 128, 16
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(out / ".triton-cache"))
    ptxas = Path(shutil.which(nvcc) or nvcc).resolve().with_name("ptxas")
    if not ptxas.is_file():
        raise FileNotFoundError(f"CUDA 13 ptxas beside nvcc is required: {ptxas}")
    for name in ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH"):
        os.environ.setdefault(name, str(ptxas))
    records, declarations = {}, []
    for name, kernel, signature, constants, grid in (
        (
            "qk",
            qk,
            dict(Q="*bf16", PK="*bf16", SK="*bf16", O="*bf16"),
            dict(P=prefix, BN=qk_tile),
            (5, triton.cdiv(prefix + 10, qk_tile)),
        ),
        (
            "av",
            av,
            dict(A="*bf16", PV="*bf16", SV="*bf16", O="*bf16", S="*fp32"),
            dict(P=prefix, QUANT=False, BK=av_tile),
            (5, 4),
        ),
        (
            "av_int8",
            av,
            dict(A="*bf16", PV="*bf16", SV="*bf16", O="*i8", S="*fp32"),
            dict(P=prefix, QUANT=True, BK=av_tile),
            (5, 4),
        ),
    ):
        # Every serving buffer is CUDA allocated and keeps a 16-byte aligned
        # base. Tell AOT compilation what the JIT normally infers from pointers.
        attrs = {
            (index,): [("tt.divisibility", pointer_alignment)] for index in range(len(signature))
        }
        warps = 4
        stages = 3 if name == "qk" else 1
        compiled = triton.compile(
            ASTSource(kernel, signature, constexprs=constants, attrs=attrs),
            target=GPUTarget("cuda", 110, 32),
            options={"num_warps": warps, "num_stages": stages},
        )
        cubin, ptx = compiled.asm["cubin"], compiled.asm["ptx"]
        meta = compiled.metadata
        parameters = re.search(r"\.entry\s+\S+\s*\((.*?)\)", ptx, re.S)
        count = len(re.findall(r"\.param\s+", parameters.group(1)))
        extra = count - len(signature)
        if extra not in (0, 1, 2) or getattr(meta, "global_scratch_size", 0):
            raise ValueError("Unsupported Triton scratch ABI")
        record = dict(
            name=meta.name,
            shared=meta.shared,
            num_warps=meta.num_warps,
            grid=grid,
            extra_arguments=extra,
            num_stages=stages,
            tensor_core_instructions={op: ptx.count(op) for op in ("mma.sync", "wgmma", "tcgen05")},
            cubin_sha256=hashlib.sha256(cubin).hexdigest(),
            ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
        )
        records[name] = record
        (out / f"{name}.cubin").write_bytes(cubin)
        (out / f"{name}.ptx").write_text(ptx)
        data = ",\n".join(
            ",".join(str(v) for v in cubin[i : i + 32]) for i in range(0, len(cubin), 32)
        )
        declarations.extend(
            (
                f"alignas(16) static const unsigned char {name}_cubin[] = {{\n{data}\n}};",
                f'static constexpr const char* {name}_name = "{meta.name}";',
                f"static constexpr int {name}_shared = {meta.shared};",
                f"static constexpr int {name}_threads = {meta.num_warps * 32};",
                f"static constexpr int {name}_extra = {extra};",
                f"static constexpr int {name}_grid_x = {grid[0]}, {name}_grid_y = {grid[1]};",
            )
        )
    declarations.append(f"static constexpr int pointer_alignment = {pointer_alignment};")
    header = "#pragma once\nnamespace pi05_attention_aot {\n" + "\n".join(declarations) + "\n}\n"
    (out / "pi05_attention_aot.cuh").write_text(header)
    result = {
        "scope": "pi05-thor-attention-aot",
        "prefix_tokens": prefix,
        "flatten_heads": True,
        "triton_version": triton.__version__,
        "target": "sm_110",
        "ptxas_version": subprocess.check_output([str(ptxas), "--version"], text=True).strip(),
        "generator_sha256": hash_file(Path(__file__)),
        "header_sha256": hashlib.sha256(header.encode()).hexdigest(),
        "qk_tile": qk_tile,
        "av_tile": av_tile,
        "pointer_alignment": pointer_alignment,
        "kernels": records,
    }
    (out / "attention-aot.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", type=int, required=True, choices=(968, 522))
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.prefix, nvcc=args.nvcc), indent=2))

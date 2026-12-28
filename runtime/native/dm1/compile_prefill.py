"""Ahead-of-time compilation of DM1 CUDA kernels. Only the cubins are linked."""

import argparse
from pathlib import Path

import fla
import triton
import triton.language as tl
from fla.modules.l2norm import l2norm_fwd_kernel
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
from fla.ops.common.chunk_o import chunk_fwd_kernel_o
from fla.ops.gated_delta_rule import chunk_fwd
from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd_kernel
from fla.ops.utils.cumsum import chunk_local_cumsum_scalar_kernel
from triton.backends.compiler import GPUTarget
from triton.language.extra.cuda import libdevice
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction


@triton.jit
def rms(x, w, y):
    col = tl.arange(0, 4096)
    offset = tl.program_id(0) * 2560 + col
    value = tl.load(x + offset, col < 2560, 0.0)
    inv = tl.rsqrt(tl.sum(value * value, 0) / 2560 + 1e-6)
    weight = tl.load(w + col, col < 2560, 0.0)
    tl.store(y + offset, value * inv * weight, col < 2560)


@triton.jit
def gated_rms(x, z, w, y, heads, extra, cot: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    offset = row * 128 + col
    value = tl.load(x + offset).to(tl.float32)
    norm = value * tl.rsqrt(tl.sum(value * value, 0) / 128 + 1e-6)
    weight = tl.load(w + col)
    gate = tl.load(z + offset + row // heads * ((256 + extra) * heads)).to(tl.float32)
    if cot:
        out = (norm * weight * gate) * tl.sigmoid(gate)
    else:
        out = norm.to(tl.bfloat16).to(tl.float32) * weight * (gate * tl.sigmoid(gate))
    tl.store(y + offset, out)


@triton.jit
def swiglu(x, y, width, cot: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    idx = row * width * 2 + col
    gate = tl.load(x + idx, col < width, 0.0).to(tl.float32)
    up = tl.load(x + idx + width, col < width, 0.0).to(tl.float32)
    act = gate * tl.sigmoid(gate)
    if cot:
        act = act.to(tl.bfloat16).to(tl.float32)
    tl.store(y + row * width + col, act * up, col < width)


@triton.jit
def gates(ba, neg, bias, beta, g, heads: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, heads)
    idx = row * heads * 2 + col
    b = tl.load(ba + idx).to(tl.float32)
    a = tl.load(ba + idx + heads).to(tl.float32) + tl.load(bias + col)
    sp = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(tl.minimum(a, 20.0))))
    tl.store(beta + row * heads + col, tl.sigmoid(b))
    tl.store(g + row * heads + col, tl.load(neg + col) * sp)


@triton.jit
def pack_qkv(x, qw, kw, cos, sin, q, k, v, length, hq, hk, capacity, slot, decode: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, 256)
    pos = tl.load(slot).to(tl.int32) + row if decode else row
    src = row * 2 * (hq + hk) * 256
    if head >= hq + hk:
        value = tl.load(x + src + (hq + head) * 256 + col)
        tl.store(v + ((head - hq - hk) * capacity + pos) * 256 + col, value)
    else:
        base = src + tl.where(head < hq, head * 2, hq + head) * 256
        weight = tl.where(head < hq, qw, kw)
        a = tl.load(x + base + col).to(tl.float32)
        inv = tl.rsqrt(tl.sum(a * a, 0) / 256 + 1e-6)
        norm = (a * inv * tl.load(weight + col)).to(tl.bfloat16).to(tl.float32)
        other = col ^ 32
        b = tl.load(x + base + other).to(tl.float32)
        partner = (b * inv * tl.load(weight + other)).to(tl.bfloat16).to(tl.float32)
        phase = row * 32 + col % 32
        rotated = norm * tl.load(cos + phase) + tl.where(col < 32, -partner, partner) * tl.load(
            sin + phase
        )
        out = tl.where(col < 64, rotated, norm)
        if head < hq:
            idx = row * hq + head if decode else head * length + row
            tl.store(q + idx * 256 + col, out)
        else:
            tl.store(k + ((head - hq) * capacity + pos) * 256 + col, out)


@triton.jit
def attention_gate(attn, x, out, hq, stride, head_stride, row_stride, cot: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, 256)
    value = tl.load(attn + head * head_stride + row * row_stride + col).to(tl.float32)
    gate = tl.sigmoid(tl.load(x + row * stride + (2 * head + 1) * 256 + col).to(tl.float32))
    if cot:
        gate = gate.to(tl.bfloat16).to(tl.float32)
    tl.store(out + (row * hq + head) * 256 + col, value * gate)


@triton.jit
def decode_conv(
    projected, weight, tail, snapshots, out, heads, snapshot_stride, rows: tl.constexpr
):
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    stride = heads * 256
    a = tl.load(tail + col)
    b = tl.load(tail + stride + col)
    c = tl.load(tail + 2 * stride + col)
    for row in tl.static_range(rows):
        d = tl.load(projected + row * heads * 386 + col)
        acc = a.to(tl.float32) * tl.load(weight + col)
        acc = tl.fma(b.to(tl.float32), tl.load(weight + stride + col), acc)
        acc = tl.fma(c.to(tl.float32), tl.load(weight + 2 * stride + col), acc)
        acc = tl.fma(d.to(tl.float32), tl.load(weight + 3 * stride + col), acc)
        tl.store(out + row * stride + col, acc * tl.sigmoid(acc))
        dst = tail if row == rows - 1 else snapshots + row * snapshot_stride
        tl.store(dst + col, b)
        tl.store(dst + stride + col, c)
        tl.store(dst + 2 * stride + col, d)
        a, b, c = b, c, d


@triton.jit
def decode_delta(
    projected,
    conv,
    neg,
    bias,
    state,
    snapshots,
    out,
    heads,
    snapshot_stride,
    rows: tl.constexpr,
    parallel: tl.constexpr,
):
    # Sharded recurrence uses K-major state and a different reduction tree.
    head = tl.program_id(1)
    key = tl.arange(0, 128)
    if parallel:
        val = tl.program_id(0) * 8 + tl.arange(0, 8)
        idx = (head * 128 + key[:, None]) * 128 + val[None, :]
    else:
        val = tl.program_id(0) * 4 + tl.arange(0, 4)
        idx = (head * 128 + val[None, :]) * 128 + key[:, None]
    mem = tl.load(state + idx)
    for row in tl.static_range(rows):
        base = conv + row * heads * 256
        group = head // 2 * 128
        q = tl.load(base + group + key).to(tl.float32)
        k = tl.load(base + heads * 64 + group + key).to(tl.float32)
        v = tl.load(base + (heads + head) * 128 + val).to(tl.float32)
        ba = projected + row * heads * 386 + 384 * heads + head
        beta = tl.sigmoid(tl.load(ba).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        a = tl.load(ba + heads).to(tl.float32) + tl.load(bias + head)
        sp = tl.where(a > 20.0, a, libdevice.log1p(tl.exp(tl.minimum(a, 20.0))))
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845
        k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
        mem *= tl.exp(tl.load(neg + head) * sp)
        update = beta * (v - tl.sum(mem * k[:, None], 0))
        mem += k[:, None] * update[None, :]
        dst = state if row == rows - 1 else snapshots + row * snapshot_stride
        tl.store(dst + idx, mem)
        tl.store(out + (row * heads + head) * 128 + val, tl.sum(mem * q[:, None], 0))


@triton.jit
def split_attention(
    q, k, v, slot, parts, lse, hq, capacity, group: tl.constexpr, block: tl.constexpr
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    pos = tl.load(slot).to(tl.int32) + row
    if tile * block > pos:
        return
    r = tl.arange(0, 16)
    d = tl.arange(0, 256)
    h = row * hq + head * group + r
    query = tl.load(q + h[:, None] * 256 + d[None, :], r[:, None] < group, 0.0)
    token = tile * block + tl.arange(0, block)
    idx = (head * capacity + token[:, None]) * 256 + d[None, :]
    keys = tl.load(k + idx, token[:, None] <= pos, 0.0)
    values = tl.load(v + idx, token[:, None] <= pos, 0.0)
    dots = tl.dot(query, tl.trans(keys)) * 0.0625
    scores = tl.where(token[None, :] <= pos, dots, -float("inf"))
    peak = tl.max(scores, 1)
    p = tl.exp2((scores - peak[:, None]) * 1.4426950408889634)
    denom = tl.sum(p, 1)
    contribution = tl.dot(p.to(tl.bfloat16), values)
    dest = h * (4096 // block) + tile
    tl.store(
        parts + dest[:, None] * 256 + d[None, :], contribution / denom[:, None], r[:, None] < group
    )
    tl.store(lse + dest, peak * 1.4426950408889634 + tl.log2(denom), r < group)


@triton.jit
def merge_attention(parts, lse, slot, projected, out, hq, stride, block: tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1)
    d = tl.program_id(2) * 32 + tl.arange(0, 32)
    tile = tl.arange(0, 4096 // block)
    idx = (row * hq + head) * (4096 // block) + tile
    active = tile * block <= tl.load(slot).to(tl.int32) + row
    logs = tl.load(lse + idx, active, -float("inf"))
    weight = tl.exp2(logs - tl.max(logs, 0))
    data = tl.load(parts + idx[:, None] * 256 + d[None, :], active[:, None], 0.0)
    x = tl.sum(data * weight[:, None], 0) / tl.sum(weight, 0)
    gate = tl.load(projected + row * stride + (2 * head + 1) * 256 + d).to(tl.float32)
    act = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    tl.store(out + (row * hq + head) * 256 + d, x.to(tl.bfloat16).to(tl.float32) * act)


@triton.jit
def vision_rope(packed, q, k, v, cos, sin, spatial):
    row = tl.program_id(0)
    head = tl.arange(0, 16)[:, None]
    col = tl.arange(0, 32)[None, :]
    angle = row % spatial * 64 + col
    dst = ((row // spatial * 16 + head) * spatial + row % spatial) * 64 + col
    src = row * 3072 + head * 64 + col
    # Match the asymmetric FMA order of the two rotary halves.
    for part in tl.static_range(2):
        out = q if part == 0 else k
        a = tl.load(packed + src + 1024 * part).to(tl.float32)
        b = tl.load(packed + src + 1024 * part + 32).to(tl.float32)
        tl.store(out + dst, a * tl.load(cos + angle) - b * tl.load(sin + angle))
        tl.store(
            out + dst + 32, tl.fma(a, tl.load(sin + angle + 32), b * tl.load(cos + angle + 32))
        )
    tl.store(v + dst, tl.load(packed + src + 2048))
    tl.store(v + dst + 32, tl.load(packed + src + 2080))


@triton.jit
def vision_norm(x, residual, total, out, weight, bias):
    col = tl.arange(0, 1024)
    idx = tl.program_id(0) * 1024 + col
    value = tl.load(x + idx) + tl.load(residual + idx).to(tl.float32)
    tl.store(total + idx, value)
    centered = value - tl.sum(value, 0) / 1024
    norm = centered * tl.rsqrt(tl.sum(centered * centered, 0) / 1024 + 1e-6)
    tl.store(out + idx, norm * tl.load(weight + col) + tl.load(bias + col))


@triton.jit
def adaptive_norm(x, weight, mod, out, delta, gate, update: tl.constexpr):
    col = tl.arange(0, 2048)
    idx = tl.program_id(0) * 2048 + col
    residual = tl.load(x + idx)
    if update:
        residual += tl.load(delta + idx).to(tl.float32) * tl.load(gate + col)
        tl.store(x + idx, residual)
    inv = tl.rsqrt(tl.sum(residual * residual, 0) / 2048 + 1e-6)
    norm = residual * inv * (1.0 + tl.load(weight + col))
    tl.store(out + idx, norm * (1.0 + tl.load(mod + col)) + tl.load(mod + 2048 + col))


@triton.jit
def action_split(
    q, k, v, sk, sv, visible, part, maxima, sums, stride, rows: tl.constexpr, splits: tl.constexpr
):
    # Distribute the action tile and the valid prefix tiles across CTAs.
    split = tl.program_id(1)
    end = tl.load(visible).to(tl.int32)
    count = 1 + tl.cdiv(end, 64)
    if split >= count:
        return
    head = tl.program_id(2)
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    d = tl.arange(0, 256)
    idx = head * rows + row
    query = tl.load(q + idx[:, None] * 256 + d[None, :], row[:, None] < rows, 0.0)
    peak = tl.full((64,), -float("inf"), tl.float32)
    denom = tl.full((64,), 0.0, tl.float32)
    acc = tl.full((64, 256), 0.0, tl.float32)
    for tile in tl.range(split, count, splits):
        n = tl.maximum(tile - 1, 0) * 64 + tl.arange(0, 64)
        ok = n < tl.where(tile == 0, 50, end)
        base = head * tl.where(tile == 0, 50 * 256, stride)
        offsets = base + n[:, None] * 256 + d[None, :]
        key = tl.load(tl.where(tile == 0, sk, k) + offsets, ok[:, None], 0.0)
        value = tl.load(tl.where(tile == 0, sv, v) + offsets, ok[:, None], 0.0)
        dots = tl.dot(query, tl.trans(key)) * 0.09016844005556021
        scores = tl.where(ok[None, :], dots, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(scores, 1))
        weights = tl.exp2(scores - new_peak[:, None])
        rescale = tl.exp2(peak - new_peak)
        denom = denom * rescale + tl.sum(weights, 1)
        acc = tl.dot(weights.to(tl.bfloat16), value, acc * rescale[:, None])
        peak = new_peak
    dest = idx * splits + split
    tl.store(part + dest[:, None] * 256 + d[None, :], acc, row[:, None] < rows)
    tl.store(maxima + dest, peak, row < rows)
    tl.store(sums + dest, denom, row < rows)


@triton.jit
def action_merge(part, maxima, sums, visible, out, splits: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    idx = tl.arange(0, splits)
    mask = idx <= tl.cdiv(tl.load(visible).to(tl.int32), 64)
    off = row * splits + idx
    peak = tl.load(maxima + off, mask, -float("inf"))
    weights = tl.exp2(peak - tl.max(peak, 0))
    denom = tl.sum(weights * tl.load(sums + off, mask, 0.0), 0)
    acc = tl.load(part + off[:, None] * 256 + col[None, :], mask[:, None], 0.0)
    tl.store(out + row * 256 + col, tl.sum(acc * weights[:, None], 0) / denom)


def compile_kernel(target, fn, signature, warps, stages=3, **constants):
    # Bypass benchmark-driven autotuning. Pin the reduction order, tile layout
    # and precision boundaries, and leave the sequence length dynamic.
    while not isinstance(fn, JITFunction):
        fn = fn.fn
    types = {"b": "*bf16", "f": "*fp32", "s": "fp32", "l": "*i64", "i": "i32"}
    runtime = iter(signature)
    sig = {
        name: "constexpr" if name in constants else types[next(runtime)] for name in fn.arg_names
    }
    if next(runtime, None) or constants.keys() - sig.keys():
        raise ValueError(f"FLA ABI mismatch in {fn.__name__}")
    attrs = {
        (i,): [["tt.divisibility", 16]]
        for i, t in enumerate(sig.values())
        if t.startswith("*") and t != "*i64"
    }
    source = ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs)
    kernel = triton.compile(
        source, target=target, options={"num_warps": warps, "num_stages": stages}
    )
    meta = kernel.metadata
    if meta.global_scratch_size or meta.profile_scratch_size or meta.num_ctas != 1:
        raise ValueError(f"Unsupported launch requirements for {fn.__name__}")
    return kernel


def compile_set(arch):
    target = GPUTarget("cuda", arch, 32)

    def build(*args, **kwargs):
        return compile_kernel(target, *args, **kwargs)

    yield build(rms, "ffb", 8)
    for cot in (False, True):
        yield build(gated_rms, "bbfbii", 2, cot=cot)
        yield build(swiglu, "bbi", 4, cot=cot)
    yield build(l2norm_fwd_kernel, "bbfsi", 4, D=128, BD=128, NB=2, BT=8)
    yield build(pack_qkv, "bffffbbbiiii", 4, slot=None, decode=False)
    for cot in (False, True):
        yield build(attention_gate, "bbbiiii", 4, cot=cot)
    yield build(pack_qkv, "bffffbbbiiiil", 2, decode=True)
    for rows in (1, 2, 3, 4, 6, 8):
        yield build(decode_conv, "bfbbbii", 1, rows=rows)
        for parallel in (False, True):
            yield build(decode_delta, "bbffffbii", 1, rows=rows, parallel=parallel)
    for group, block in ((4, 64), (4, 32), (2, 32)):
        yield build(split_attention, "bbblffii", 4, group=group, block=block)
        yield build(merge_attention, "fflbbii", 4, block=block)
    yield build(vision_rope, "bbbbffi", 4)
    yield build(vision_norm, "fbffff", 8)
    yield build(adaptive_norm, "fffb", 8, delta=None, gate=None, update=False)
    yield build(adaptive_norm, "fffbbf", 8, update=True)
    yield build(adaptive_norm, "ffffbf", 8, update=True)
    for heads in (32, 16, 8, 4):
        splits = 256 // heads
        yield build(
            action_split, "bbbbblfffi", 8, 1, rows=100 if heads == 4 else 200, splits=splits
        )
        yield build(action_merge, "ffflb", 4, splits=splits)
        common = dict(H=heads, HV=heads, K=128, BT=64, USE_G=True, IS_VARLEN=False, cu_seqlens=None)
        yield build(gates, "bffbf", 1, heads=heads)
        yield build(
            chunk_local_cumsum_scalar_kernel,
            "ffsi",
            8,
            cu_seqlens=None,
            chunk_indices=None,
            B=1,
            H=heads,
            BT=64,
            REVERSE=False,
            HAS_SCALE=True,
            IS_VARLEN=False,
            HEAD_FIRST=False,
        )
        yield build(
            chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel,
            "bfbbi",
            1,
            **common,
            chunk_indices=None,
            BC=16,
            BK=64,
        )
        yield build(
            recompute_w_u_fwd_kernel,
            "bbbbbbfi",
            4,
            **common,
            chunk_indices=None,
            V=128,
            BK=64,
            BV=64,
        )
        yield build(
            chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
            "bbbbfbfi",
            # Match FLA 0.5.2's Blackwell guard for the Triton 3.6 tl.dot recurrence.
            2 if arch == 120 else 4,
            2,
            **common,
            gk=None,
            h0=None,
            chunk_offsets=None,
            V=128,
            BV=32,
            USE_GK=False,
            USE_INITIAL_STATE=False,
            STORE_FINAL_STATE=True,
            SAVE_NEW_VALUE=True,
            STATE_V_FIRST=False,
        )
        yield build(
            chunk_fwd_kernel_o,
            "bbbbfbsi",
            8,
            **common,
            g_gamma=None,
            chunk_indices=None,
            V=128,
            BK=128,
            BV=128,
            USE_G_GAMMA=False,
            STATE_V_FIRST=False,
        )


def generate(path, architectures):
    if fla.__version__ != "0.5.2" or triton.__version__ != "3.6.0":
        raise RuntimeError("DM1 requires fla-core 0.5.2 and Triton 3.6.0 at build time")
    # FLA otherwise probes the build host, which can have no visible GPU.
    chunk_fwd.SOLVE_TRIL_DOT_PRECISION = tl.constexpr("tf32")
    cases = []
    with path.open("w") as output:
        for arch in architectures:
            entries = []
            for i, kernel in enumerate(compile_set(arch)):
                name = f"sm{arch}_{i}"
                binary = kernel.asm["cubin"]
                meta = kernel.metadata
                print(f"alignas(16) static const char {name}[] =", file=output)
                for j in range(0, len(binary), 64):
                    data = binary[j : j + 64]
                    print('"' + "".join(f"\\x{b:02x}" for b in data) + '"', file=output)
                print(";", file=output)
                entries.append(
                    f'Image{{{name}, "{meta.name}", {32 * meta.num_warps}, {meta.shared}}}'
                )
            if len(entries) != 71:
                raise ValueError("Kernel count does not match the native Images layout")
            print(f"static const Images kernels{arch} = {{" + ",".join(entries) + "};", file=output)
            cases.append(f"case {arch}: return &kernels{arch};")
        print(
            "const Images* images(int sm) {switch(sm){"
            + "".join(cases)
            + "default:return nullptr;}}",
            file=output,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("architectures", nargs="+", type=int)
    args = parser.parse_args()
    generate(args.output, args.architectures)

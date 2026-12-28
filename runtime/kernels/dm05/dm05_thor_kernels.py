"""Thor fast-path specializations; shared kernels live in dm05_common_kernels.

Offline-only, extracted from ref/dexinf-thor (Apache-2.0).
Reference gitlink: 571c2db86480b32d2e356c50e10aed72a93b14ec.
"""

import triton
import triton.language as tl
from triton.language.extra.libdevice import rint as tl_rint
from triton.language.extra.libdevice import rsqrt as tl_rsqrt
from dm05_common_kernels import (
    _adarmsnorm_values,
    _gated_postnorm_residual,
    _geglu_tanh_approx as _geglu_tanh_approx,
    _nvfp4_scale_offsets as _nvfp4_scale_offsets,
    _quantize_nvfp4_blocks as _quantize_nvfp4_blocks,
    _suffix_attn_value_kernel as _suffix_attn_value_kernel,
    _suffix_qk_logits_kernel as _suffix_qk_logits_kernel,
    _suffix_softmax_kernel as _suffix_softmax_kernel,
)


@triton.jit
def _prefix_image_attention_kernel(
    query_ptr, key_ptr, value_ptr, valid_ptr, type_ptr, group_ptr, output_ptr,
    SEQ_LEN: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """FP16 GQA with causal-or-same-image visibility for any camera count.

    Head-major Q/K/V and token-major output match the retained FA2 path.
    Masked query rows are zero, including during CUDA Graph replay.
    """
    blocks: tl.constexpr = triton.cdiv(SEQ_LEN, BLOCK_M)
    head = tl.program_id(0) // blocks
    rows = (tl.program_id(0) % blocks) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, 256)
    q = tl.load(query_ptr + (head * SEQ_LEN + rows[:, None]) * 256 + dims[None, :],
                rows[:, None] < SEQ_LEN, 0)
    q_valid = tl.load(valid_ptr + rows, rows < SEQ_LEN, 0) != 0
    q_type = tl.load(type_ptr + rows, rows < SEQ_LEN, 0)
    q_group = tl.load(group_ptr + rows, rows < SEQ_LEN, -1)
    maximum = tl.full([BLOCK_M], -float("inf"), tl.float32)
    denominator = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, 256], tl.float32)
    for start in range(0, SEQ_LEN, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        k = tl.load(key_ptr + ((head // 2) * SEQ_LEN + cols[None, :]) * 256 + dims[:, None],
                    cols[None, :] < SEQ_LEN, 0)
        v = tl.load(value_ptr + ((head // 2) * SEQ_LEN + cols[:, None]) * 256 + dims[None, :],
                    cols[:, None] < SEQ_LEN, 0)
        k_valid = tl.load(valid_ptr + cols, cols < SEQ_LEN, 0) != 0
        k_type = tl.load(type_ptr + cols, cols < SEQ_LEN, 0)
        k_group = tl.load(group_ptr + cols, cols < SEQ_LEN, -1)
        same_image = (q_type[:, None] == 1) & (k_type[None, :] == 1) & (q_group[:, None] == k_group[None, :])
        visible = q_valid[:, None] & k_valid[None, :] & ((rows[:, None] >= cols[None, :]) | same_image)
        scores = tl.dot(q, k) * (0.0625 * 1.4426950408889634)
        scores = tl.where(visible, scores, -float("inf"))
        updated = tl.maximum(maximum, tl.max(scores, 1))
        safe = tl.where(updated == -float("inf"), 0.0, updated)
        correction = tl.exp2(maximum - safe)
        probability = tl.exp2(scores - safe[:, None])
        denominator = denominator * correction + tl.sum(probability, 1)
        accumulator *= correction[:, None]
        accumulator = tl.dot(probability.to(q.dtype), v, accumulator)
        maximum = updated
    result = accumulator / tl.where(denominator == 0, 1.0, denominator)[:, None]
    tl.store(output_ptr + (rows[:, None] * 8 + head) * 256 + dims[None, :],
             result, rows[:, None] < SEQ_LEN)


@triton.jit
def _thor_gemma_rmsnorm(X, W, Y, RSTD):
    # The reference retains Liger's row-wise Gemma RMSNorm at bucket 896.
    # Match its FP32 arithmetic, libdevice rsqrt, 4096-wide/8-warp reduction
    # and saved reciprocal RMS. Other buckets use the retained CUDA kernels.
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 4096)
    x = tl.load(X + row * 2560 + col, col < 2560, 0).to(tl.float32)
    w = tl.load(W + col, col < 2560, 0).to(tl.float32)
    rstd = tl_rsqrt(tl.sum(x * x, 0) / 2560 + 1.0e-6)
    tl.store(RSTD + row, rstd)
    y = (x * rstd) * (1.0 + w)
    tl.store(Y + row * 2560 + col, y.to(tl.bfloat16), col < 2560)


@triton.jit
def _quantize_int8_row(values):
    """Per-token symmetric INT8 packing, without an intermediate BF16 cast."""
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) / 127.0
    quantized = tl.maximum(-127.0, tl.minimum(127.0, tl_rint(values / scale)))
    return quantized.to(tl.int8), scale


@triton.jit
def _input_adarmsnorm_quantize_kernel(
    x_ptr,
    modulation_ptr,
    quant_ptr,
    quant_scale_ptr,
    mod_stride_b: tl.constexpr,
    mod_stride_h: tl.constexpr,
    quant_scale_stride: tl.constexpr,
    rows: tl.constexpr,
    seq_len: tl.constexpr,
    hidden: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """AdaRMSNorm and per-token symmetric INT8 quantization in one pass."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    for row in range(pid, rows, tl.num_programs(0)):
        mask = offs < hidden
        x = tl.load(x_ptr + row * hidden + offs, mask=mask, other=0.0).to(tl.float32)
        batch = row // seq_len
        modulation_scale = tl.load(
            modulation_ptr + batch * mod_stride_b + offs * mod_stride_h,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        shift = tl.load(
            modulation_ptr + batch * mod_stride_b + (hidden + offs) * mod_stride_h,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        out = _adarmsnorm_values(x, modulation_scale, shift, hidden, eps)
        quantized, activation_scale = _quantize_int8_row(out)
        tl.store(
            quant_ptr + row * hidden + offs,
            quantized,
            mask=mask,
        )
        tl.store(
            quant_scale_ptr + row * quant_scale_stride,
            activation_scale,
        )


@triton.jit
def _attn_postnorm_residual_prenorm_quantize_kernel(
    attn_ptr,
    suffix_ptr,
    attn_gate_ptr,
    post_norm_weight_ptr,
    mlp_modulation_ptr,
    residual_ptr,
    quant_ptr,
    quant_scale_ptr,
    attn_gate_stride_b: tl.constexpr,
    attn_gate_stride_h: tl.constexpr,
    mlp_mod_stride_b: tl.constexpr,
    mlp_mod_stride_h: tl.constexpr,
    quant_scale_stride: tl.constexpr,
    rows: tl.constexpr,
    seq_len: tl.constexpr,
    hidden: tl.constexpr,
    post_eps: tl.constexpr,
    pre_eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Attention residual/pre-norm plus GateUp input quantization."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    for row in range(pid, rows, tl.num_programs(0)):
        mask = offs < hidden
        attn = tl.load(attn_ptr + row * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        post_w = tl.load(post_norm_weight_ptr + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        suffix = tl.load(suffix_ptr + row * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        batch = row // seq_len
        attn_gate = tl.load(
            attn_gate_ptr + batch * attn_gate_stride_b + offs * attn_gate_stride_h,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        residual = _gated_postnorm_residual(
            attn, post_w, suffix, attn_gate, hidden, post_eps
        )
        tl.store(residual_ptr + row * hidden + offs, residual, mask=mask)

        residual_fp32 = residual.to(tl.float32)
        mlp_scale = tl.load(
            mlp_modulation_ptr + batch * mlp_mod_stride_b + offs * mlp_mod_stride_h,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        mlp_shift = tl.load(
            mlp_modulation_ptr
            + batch * mlp_mod_stride_b
            + (hidden + offs) * mlp_mod_stride_h,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        mlp_input = _adarmsnorm_values(
            residual_fp32, mlp_scale, mlp_shift, hidden, pre_eps
        )
        quantized, activation_scale = _quantize_int8_row(mlp_input)
        tl.store(
            quant_ptr + row * hidden + offs,
            quantized,
            mask=mask,
        )
        tl.store(
            quant_scale_ptr + row * quant_scale_stride,
            activation_scale,
        )


@triton.jit
def _post_ffn_norm_residual_prenorm_quantize_kernel(
    mlp_out_ptr,
    residual_ptr,
    mlp_gate_ptr,
    post_weight_ptr,
    next_modulation_ptr,
    layer_out_ptr,
    quant_ptr,
    quant_scale_ptr,
    gate_stride_b: tl.constexpr,
    gate_stride_h: tl.constexpr,
    mod_stride_b: tl.constexpr,
    mod_stride_h: tl.constexpr,
    quant_scale_stride: tl.constexpr,
    rows: tl.constexpr,
    seq_len: tl.constexpr,
    hidden: tl.constexpr,
    post_eps: tl.constexpr,
    pre_eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Keep both BF16 rounding boundaries before next-layer INT8 packing."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < hidden
    for row in range(pid, rows, tl.num_programs(0)):
        batch = row // seq_len
        mlp = tl.load(mlp_out_ptr + row * hidden + offs, mask, 0).to(tl.float32)
        weight = tl.load(post_weight_ptr + offs, mask, 0).to(tl.float32)
        residual = tl.load(residual_ptr + row * hidden + offs, mask, 0).to(tl.float32)
        gate = tl.load(
            mlp_gate_ptr + batch * gate_stride_b + offs * gate_stride_h,
            mask,
            0,
        ).to(tl.float32)
        layer_out = _gated_postnorm_residual(
            mlp, weight, residual, gate, hidden, post_eps
        )
        tl.store(layer_out_ptr + row * hidden + offs, layer_out, mask)

        x = layer_out.to(tl.float32)
        scale = tl.load(
            next_modulation_ptr + batch * mod_stride_b + offs * mod_stride_h,
            mask,
            0,
        ).to(tl.float32)
        shift = tl.load(
            next_modulation_ptr + batch * mod_stride_b + (hidden + offs) * mod_stride_h,
            mask,
            0,
        ).to(tl.float32)
        out = _adarmsnorm_values(x, scale, shift, hidden, pre_eps)
        quantized, activation_scale = _quantize_int8_row(out)
        tl.store(quant_ptr + row * hidden + offs, quantized, mask)
        tl.store(quant_scale_ptr + row * quant_scale_stride, activation_scale)


@triton.jit
def _prefix_geglu_quantize_fp4_kernel(
    gate_ptr,
    up_ptr,
    hidden_out_storage_ptr,
    hidden_out_scale_ptr,
    global_scale_ptr,
    rows: tl.constexpr,
    intermediate: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(intermediate, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid - pid_m * grid_n

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (m_offsets[:, None] < rows) & (n_offsets[None, :] < intermediate)
    offsets = m_offsets[:, None] * intermediate + n_offsets[None, :]
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    hidden = _geglu_tanh_approx(gate, up).to(tl.float32)
    global_scale = tl.load(global_scale_ptr).to(tl.float32)
    packed, block_scale = _quantize_nvfp4_blocks(
        tl.reshape(hidden, BLOCK_M * BLOCK_N),
        global_scale,
        BLOCK_VALUES=BLOCK_M * BLOCK_N,
    )
    packed = tl.reshape(packed, BLOCK_M, BLOCK_N // 2)
    packed_n_offsets = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    tl.store(
        hidden_out_storage_ptr
        + m_offsets[:, None] * (intermediate // 2)
        + packed_n_offsets[None, :],
        packed,
        mask=(m_offsets[:, None] < rows)
        & (packed_n_offsets[None, :] < intermediate // 2),
    )

    scale_indices = tl.arange(0, BLOCK_M * (BLOCK_N // 16))
    scale_rows = pid_m * BLOCK_M + scale_indices // (BLOCK_N // 16)
    scale_columns = pid_n * (BLOCK_N // 16) + scale_indices % (BLOCK_N // 16)
    scale_offsets = _nvfp4_scale_offsets(
        scale_rows,
        scale_columns,
        logical_scale_columns=intermediate // 16,
    )
    tl.store(
        hidden_out_scale_ptr + scale_offsets,
        block_scale,
        mask=(scale_rows < rows) & (scale_columns < intermediate // 16),
    )


@triton.jit
def _finish_chunk(
    rounded,
    pre_rms,
    pre_weight,
    global_scale,
    packed_ptr,
    scale_ptr,
    row,
    H_START: tl.constexpr,
):
    offsets = H_START + tl.arange(0, 1024)
    pre_w = tl.load(pre_weight + offsets, offsets < 2560, 0).to(tl.float32)
    mlp_input = rounded.to(tl.float32) * pre_rms * (1.0 + pre_w)
    packed, scales = _quantize_nvfp4_blocks(mlp_input, global_scale, BLOCK_VALUES=1024)
    packed_offsets = H_START // 2 + tl.arange(0, 512)
    tl.store(packed_ptr + row * 1280 + packed_offsets, packed, packed_offsets < 1280)
    blocks = H_START // 16 + tl.arange(0, 64)
    scale_offsets = _nvfp4_scale_offsets(row, blocks, logical_scale_columns=160)
    tl.store(scale_ptr + scale_offsets, scales, blocks < 160)


@triton.jit
def attn_norm_pack_kernel(
    attn_ptr,
    hidden_ptr,
    post_weight,
    pre_weight,
    residual_ptr,
    packed_ptr,
    scale_ptr,
    global_scale_ptr,
    POST_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, 1024)
    tail = offsets + 2048 < 2560
    a0 = tl.load(attn_ptr + row * 2560 + offsets).to(tl.float32)
    a1 = tl.load(attn_ptr + row * 2560 + 1024 + offsets).to(tl.float32)
    a2 = tl.load(attn_ptr + row * 2560 + 2048 + offsets, tail, 0).to(tl.float32)
    attn_ss = tl.zeros((), tl.float32)
    attn_ss += tl.sum(a0 * a0, axis=0)
    attn_ss += tl.sum(a1 * a1, axis=0)
    attn_ss += tl.sum(a2 * a2, axis=0)
    post_rms = tl.rsqrt(attn_ss / 2560 + POST_EPS)

    w0 = tl.load(post_weight + offsets).to(tl.float32)
    w1 = tl.load(post_weight + 1024 + offsets).to(tl.float32)
    w2 = tl.load(post_weight + 2048 + offsets, tail, 0).to(tl.float32)
    h0 = tl.load(hidden_ptr + row * 2560 + offsets).to(tl.float32)
    h1 = tl.load(hidden_ptr + row * 2560 + 1024 + offsets).to(tl.float32)
    h2 = tl.load(hidden_ptr + row * 2560 + 2048 + offsets, tail, 0).to(tl.float32)
    r0 = h0 + a0 * post_rms * (1.0 + w0)
    r1 = h1 + a1 * post_rms * (1.0 + w1)
    r2 = h2 + a2 * post_rms * (1.0 + w2)
    residual_ss = tl.zeros((), tl.float32)
    residual_ss += tl.sum(r0 * r0, axis=0)
    residual_ss += tl.sum(r1 * r1, axis=0)
    residual_ss += tl.sum(r2 * r2, axis=0)
    pre_rms = tl.rsqrt(residual_ss / 2560 + PRE_EPS)

    # The statistic uses FP32 residuals, but the MLP consumes BF16-rounded
    # residuals, matching the original global store followed by load.
    rounded0 = r0.to(tl.bfloat16)
    rounded1 = r1.to(tl.bfloat16)
    rounded2 = r2.to(tl.bfloat16)
    tl.store(residual_ptr + row * 2560 + offsets, rounded0)
    tl.store(residual_ptr + row * 2560 + 1024 + offsets, rounded1)
    tl.store(residual_ptr + row * 2560 + 2048 + offsets, rounded2, tail)
    global_scale = tl.load(global_scale_ptr).to(tl.float32)
    _finish_chunk(
        rounded0, pre_rms, pre_weight, global_scale, packed_ptr, scale_ptr, row, 0
    )
    _finish_chunk(
        rounded1,
        pre_rms,
        pre_weight,
        global_scale,
        packed_ptr,
        scale_ptr,
        row,
        1024,
    )
    _finish_chunk(
        rounded2,
        pre_rms,
        pre_weight,
        global_scale,
        packed_ptr,
        scale_ptr,
        row,
        2048,
    )


@triton.jit
def post_ffn_norm_kernel(Mlp, Residual, Weight, Out, EPS: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, 1024)
    base = row * 2560
    x0 = tl.load(Mlp + base + offsets).to(tl.float32)
    x1 = tl.load(Mlp + base + 1024 + offsets).to(tl.float32)
    x2 = tl.load(Mlp + base + 2048 + offsets, offsets < 512, other=0).to(tl.float32)

    # Keep three separate 1024-element reductions, in the reference order.
    # A single 4096-element reduction would change FP32 rounding.
    square_sum = tl.full((), 0.0, tl.float32)
    square_sum += tl.sum(x0 * x0, axis=0)
    square_sum += tl.sum(x1 * x1, axis=0)
    square_sum += tl.sum(x2 * x2, axis=0)
    rms = tl.rsqrt(square_sum / 2560 + EPS)

    w0 = tl.load(Weight + offsets).to(tl.float32)
    r0 = tl.load(Residual + base + offsets).to(tl.float32)
    y0 = r0 + x0 * rms * (1.0 + w0)
    tl.store(Out + base + offsets, y0.to(tl.bfloat16))

    w1 = tl.load(Weight + 1024 + offsets).to(tl.float32)
    r1 = tl.load(Residual + base + 1024 + offsets).to(tl.float32)
    y1 = r1 + x1 * rms * (1.0 + w1)
    tl.store(Out + base + 1024 + offsets, y1.to(tl.bfloat16))

    w2 = tl.load(Weight + 2048 + offsets, offsets < 512, other=0).to(tl.float32)
    r2 = tl.load(Residual + base + 2048 + offsets, offsets < 512, other=0).to(
        tl.float32
    )
    y2 = r2 + x2 * rms * (1.0 + w2)
    tl.store(Out + base + 2048 + offsets, y2.to(tl.bfloat16), offsets < 512)


@triton.jit
def _prefix_projection_amax_partial_kernel(
    X, Partial, N: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0).to(tl.float32)
    tl.store(Partial + tl.program_id(0), tl.max(tl.abs(x), 0))


@triton.jit
def _prefix_projection_finish_scale_kernel(
    Partial, Scale, N: tl.constexpr, MAX: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.arange(0, BLOCK)
    amax = tl.max(tl.load(Partial + offsets, offsets < N, other=0), 0)
    tl.store(Scale, tl.maximum(amax / MAX, 1e-12))


@triton.jit
def _prefix_projection_pack_fp8_kernel(
    X, Q, Scale, N: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0).to(tl.float32)
    x = tl.minimum(tl.maximum(x / tl.load(Scale), -448.0), 448.0)
    tl.store(Q + offsets, x, offsets < N)

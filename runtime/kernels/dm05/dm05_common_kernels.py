"""Shared offline DM05 Triton kernels (Apache-2.0).

Extracted from ref/dexinf-thor, gitlink 571c2db86480b32d2e356c50e10aed72a93b14ec.
Default and thorFP8 AOT builds use these definitions; inference stays in C++.
"""

import triton
import triton.language as tl
from triton.language.extra.libdevice import rint as tl_rint
from triton.language.extra.libdevice import tanh as tl_tanh


@triton.jit
def _adarmsnorm_values(x, scale, shift, hidden: tl.constexpr, eps: tl.constexpr):
    """FP32 AdaRMSNorm; the caller owns the BF16/INT8 rounding boundary."""
    rms = tl.rsqrt(tl.sum(x * x) / hidden + eps)
    return x * rms * (1.0 + scale) + shift


@triton.jit
def _gated_postnorm_residual(
    x, weight, residual, gate, hidden: tl.constexpr, eps: tl.constexpr
):
    """Preserve both BF16 rounding boundaries in the suffix residual path."""
    rms = tl.rsqrt(tl.sum(x * x) / hidden + eps)
    normalized = (x * rms * (1.0 + weight)).to(tl.bfloat16)
    return (residual + normalized.to(tl.float32) * gate).to(tl.bfloat16)


@triton.jit
def _geglu_tanh_approx(gate, up):
    gate_cubed = gate * gate * gate
    tanh_arg = 0.7978845608028654 * (gate + 0.044715 * gate_cubed)
    gate_act = 0.5 * gate * (1.0 + tl_tanh(tanh_arg))
    return gate_act.to(tl.bfloat16) * up


@triton.jit
def _quantize_nvfp4_blocks(
    values,
    global_scale,
    BLOCK_VALUES: tl.constexpr,
):
    """Quantize a flat power-of-two tile in independent groups of 16."""

    block_values = tl.reshape(values, BLOCK_VALUES // 16, 16)
    block_amax = tl.max(tl.abs(block_values), axis=1)
    block_scale = tl.minimum(448.0, block_amax / (6.0 * global_scale))
    block_scale_fp8 = block_scale.to(tl.float8e4nv)
    decode_scale = block_scale_fp8.to(tl.float32) * global_scale
    normalized = tl.where(
        decode_scale[:, None] > 0.0,
        block_values / decode_scale[:, None],
        0.0,
    )
    magnitude = tl.abs(normalized)
    code_dtype: tl.constexpr = tl.uint8
    code = (magnitude >= 0.25).to(code_dtype)
    code += (magnitude >= 0.75).to(code_dtype)
    code += (magnitude >= 1.25).to(code_dtype)
    code += (magnitude >= 1.75).to(code_dtype)
    code += (magnitude >= 2.5).to(code_dtype)
    code += (magnitude >= 3.5).to(code_dtype)
    code += (magnitude >= 5.0).to(code_dtype)
    code += (normalized < 0.0).to(code_dtype) * 8
    code_pairs = tl.reshape(code, BLOCK_VALUES // 2, 2)
    code_low, code_high = tl.split(code_pairs)
    packed = code_low + code_high * 16
    return packed, block_scale_fp8


@triton.jit
def _nvfp4_scale_offsets(
    row_offsets,
    block_offsets,
    logical_scale_columns: tl.constexpr,
):
    """Map logical [row, block] indices to Blackwell 32x4x4 storage."""

    scale_tiles_per_row = tl.cdiv(logical_scale_columns, 4)
    tile_offset = 512 * (
        (row_offsets // 128) * scale_tiles_per_row + block_offsets // 4
    )
    outer = row_offsets % 128
    inner = block_offsets % 4
    return tile_offset + (outer % 32) * 16 + (outer // 32) * 4 + inner


@triton.jit
def _prefix_image_merge_kernel(
    input_ids_ptr,
    image_features_ptr,
    inputs_embeds_ptr,
    image_token_id: tl.constexpr,
    seq_len: tl.constexpr,
    hidden: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    token = tl.load(input_ids_ptr + seq_idx)
    is_image = token == image_token_id

    scan_offsets = tl.arange(0, BLOCK_SCAN)
    image_count = tl.full((), 0, dtype=tl.int32)
    for start in range(0, seq_len, BLOCK_SCAN):
        offsets = start + scan_offsets
        mask = (offsets <= seq_idx) & (offsets < seq_len)
        ids = tl.load(input_ids_ptr + offsets, mask=mask, other=-1)
        image_count += tl.sum(tl.where(ids == image_token_id, 1, 0), axis=0)

    image_idx = image_count - 1
    hidden_offsets = tl.arange(0, BLOCK_H)
    for hidden_start in range(0, hidden, BLOCK_H):
        h = hidden_start + hidden_offsets
        copy_mask = (h < hidden) & is_image
        values = tl.load(
            image_features_ptr + image_idx * hidden + h,
            mask=copy_mask,
            other=0.0,
        )
        tl.store(
            inputs_embeds_ptr + seq_idx * hidden + h,
            values,
            mask=copy_mask,
        )


@triton.jit
def _qkv_qknorm_rope_split_kernel(
    qkv_ptr,
    q_norm_weight_ptr,
    k_norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    query_ptr,
    key_ptr,
    value_ptr,
    rows: tl.constexpr,
    batch_size: tl.constexpr,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    total_qkv: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    total_heads: tl.constexpr = q_heads + kv_heads + kv_heads
    half_dim: tl.constexpr = head_dim // 2
    dim_offsets = tl.arange(0, BLOCK_D)
    for idx in range(pid, rows * total_heads, tl.num_programs(0)):
        row = idx // total_heads
        head_idx = idx - row * total_heads
        batch = row // seq_len
        token = row - batch * seq_len
        head_offset = head_idx * head_dim

        raw = tl.load(
            qkv_ptr + row * total_qkv + head_offset + dim_offsets,
            mask=dim_offsets < head_dim,
            other=0.0,
        ).to(tl.float32)

        if head_idx < q_heads + kv_heads:
            is_q = head_idx < q_heads
            rms = tl.rsqrt(tl.sum(raw * raw) / head_dim + eps)
            rot_offsets = tl.where(
                dim_offsets < half_dim,
                dim_offsets + half_dim,
                dim_offsets - half_dim,
            )
            rot_raw = tl.load(
                qkv_ptr + row * total_qkv + head_offset + rot_offsets,
                mask=rot_offsets < head_dim,
                other=0.0,
            ).to(tl.float32)
            if is_q:
                norm_w = tl.load(
                    q_norm_weight_ptr + dim_offsets,
                    mask=dim_offsets < head_dim,
                    other=0.0,
                ).to(tl.float32)
                rot_w = tl.load(
                    q_norm_weight_ptr + rot_offsets,
                    mask=rot_offsets < head_dim,
                    other=0.0,
                ).to(tl.float32)
            else:
                kv_head = head_idx - q_heads
                norm_w = tl.load(
                    k_norm_weight_ptr + dim_offsets,
                    mask=dim_offsets < head_dim,
                    other=0.0,
                ).to(tl.float32)
                rot_w = tl.load(
                    k_norm_weight_ptr + rot_offsets,
                    mask=rot_offsets < head_dim,
                    other=0.0,
                ).to(tl.float32)
            val = raw * rms * (1.0 + norm_w)
            rot = rot_raw * rms * (1.0 + rot_w)
            rot = tl.where(dim_offsets < half_dim, -rot, rot)
            cos = tl.load(
                cos_ptr + row * head_dim + dim_offsets,
                mask=dim_offsets < head_dim,
                other=1.0,
            ).to(tl.float32)
            sin = tl.load(
                sin_ptr + row * head_dim + dim_offsets,
                mask=dim_offsets < head_dim,
                other=0.0,
            ).to(tl.float32)
            rope_out_fp32 = val * cos + rot * sin
            out = rope_out_fp32.to(tl.bfloat16)
            if is_q:
                tl.store(
                    query_ptr
                    + ((batch * q_heads + head_idx) * seq_len + token) * head_dim
                    + dim_offsets,
                    out,
                    mask=dim_offsets < head_dim,
                )
            else:
                kv_head = head_idx - q_heads
                key_offset = (
                    (batch * kv_heads + kv_head) * seq_len + token
                ) * head_dim + dim_offsets
                tl.store(
                    key_ptr + key_offset,
                    out,
                    mask=dim_offsets < head_dim,
                )
        else:
            kv_head = head_idx - q_heads - kv_heads
            value = raw.to(tl.bfloat16)
            value_offset = (
                (batch * kv_heads + kv_head) * seq_len + token
            ) * head_dim + dim_offsets
            tl.store(
                value_ptr + value_offset,
                value,
                mask=dim_offsets < head_dim,
            )


@triton.jit
def _input_adarmsnorm_kernel(
    x_ptr,
    modulation_ptr,
    prenorm_ptr,
    mod_stride_b: tl.constexpr,
    mod_stride_h: tl.constexpr,
    rows: tl.constexpr,
    seq_len: tl.constexpr,
    hidden: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    for row in range(pid, rows, tl.num_programs(0)):
        x = tl.load(
            x_ptr + row * hidden + offs,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        batch = row // seq_len
        scale = tl.load(
            modulation_ptr + batch * mod_stride_b + offs * mod_stride_h,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        shift = tl.load(
            modulation_ptr + batch * mod_stride_b + (hidden + offs) * mod_stride_h,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        out = _adarmsnorm_values(x, scale, shift, hidden, eps)
        tl.store(
            prenorm_ptr + row * hidden + offs,
            out.to(tl.bfloat16),
            mask=offs < hidden,
        )


@triton.jit
def _attn_postnorm_residual_prenorm_kernel(
    attn_ptr,
    suffix_ptr,
    attn_gate_ptr,
    post_norm_weight_ptr,
    mlp_modulation_ptr,
    residual_ptr,
    mlp_input_ptr,
    attn_gate_stride_b: tl.constexpr,
    attn_gate_stride_h: tl.constexpr,
    mlp_mod_stride_b: tl.constexpr,
    mlp_mod_stride_h: tl.constexpr,
    rows: tl.constexpr,
    seq_len: tl.constexpr,
    hidden: tl.constexpr,
    post_eps: tl.constexpr,
    pre_eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    for row in range(pid, rows, tl.num_programs(0)):
        attn = tl.load(
            attn_ptr + row * hidden + offs,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        post_w = tl.load(
            post_norm_weight_ptr + offs,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        suffix = tl.load(
            suffix_ptr + row * hidden + offs,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        batch = row // seq_len
        attn_gate = tl.load(
            attn_gate_ptr + batch * attn_gate_stride_b + offs * attn_gate_stride_h,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        residual = _gated_postnorm_residual(
            attn, post_w, suffix, attn_gate, hidden, post_eps
        )
        tl.store(
            residual_ptr + row * hidden + offs,
            residual,
            mask=offs < hidden,
        )

        residual_fp32 = residual.to(tl.float32)
        mlp_scale = tl.load(
            mlp_modulation_ptr + batch * mlp_mod_stride_b + offs * mlp_mod_stride_h,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        mlp_shift = tl.load(
            mlp_modulation_ptr
            + batch * mlp_mod_stride_b
            + (hidden + offs) * mlp_mod_stride_h,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        mlp_input = _adarmsnorm_values(
            residual_fp32, mlp_scale, mlp_shift, hidden, pre_eps
        )
        tl.store(
            mlp_input_ptr + row * hidden + offs,
            mlp_input.to(tl.bfloat16),
            mask=offs < hidden,
        )


@triton.jit
def _post_ffn_norm_residual_kernel(
    mlp_out_ptr,
    residual_ptr,
    mlp_gate_ptr,
    post_ffn_norm_weight_ptr,
    layer_out_ptr,
    mlp_gate_stride_b: tl.constexpr,
    mlp_gate_stride_h: tl.constexpr,
    rows: tl.constexpr,
    seq_len: tl.constexpr,
    hidden: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    for row in range(pid, rows, tl.num_programs(0)):
        mlp_out = tl.load(
            mlp_out_ptr + row * hidden + offs,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        post_w = tl.load(
            post_ffn_norm_weight_ptr + offs,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        residual = tl.load(
            residual_ptr + row * hidden + offs,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        batch = row // seq_len
        mlp_gate = tl.load(
            mlp_gate_ptr + batch * mlp_gate_stride_b + offs * mlp_gate_stride_h,
            mask=offs < hidden,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            layer_out_ptr + row * hidden + offs,
            _gated_postnorm_residual(mlp_out, post_w, residual, mlp_gate, hidden, eps),
            mask=offs < hidden,
        )


@triton.jit
def _prefix_attn_postnorm_residual_prenorm_kernel(
    attn_embeds_ptr,
    hidden_states_ptr,
    post_attention_weight_ptr,
    pre_feedforward_weight_ptr,
    residual_ptr,
    mlp_input_ptr,
    rows: tl.constexpr,
    hidden: tl.constexpr,
    post_eps: tl.constexpr,
    pre_eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    for row in range(pid, rows, tl.num_programs(0)):
        attn_sq_sum = tl.zeros((), dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            h_offsets = h_start + offs
            attn = tl.load(
                attn_embeds_ptr + row * hidden + h_offsets,
                mask=h_offsets < hidden,
                other=0.0,
            ).to(tl.float32)
            attn_sq_sum += tl.sum(attn * attn, axis=0)
        post_rms = tl.rsqrt(attn_sq_sum / hidden + post_eps)

        residual_sq_sum = tl.zeros((), dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            h_offsets = h_start + offs
            h_mask = h_offsets < hidden
            attn = tl.load(
                attn_embeds_ptr + row * hidden + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            post_w = tl.load(
                post_attention_weight_ptr + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            attn_normed = attn * post_rms * (1.0 + post_w)
            hidden_states = tl.load(
                hidden_states_ptr + row * hidden + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            residual = hidden_states + attn_normed
            tl.store(
                residual_ptr + row * hidden + h_offsets,
                residual.to(tl.bfloat16),
                mask=h_mask,
            )
            residual_sq_sum += tl.sum(residual * residual, axis=0)

        pre_rms = tl.rsqrt(residual_sq_sum / hidden + pre_eps)
        for h_start in range(0, hidden, BLOCK_H):
            h_offsets = h_start + offs
            h_mask = h_offsets < hidden
            residual = tl.load(
                residual_ptr + row * hidden + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            pre_w = tl.load(
                pre_feedforward_weight_ptr + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            mlp_input = residual * pre_rms * (1.0 + pre_w)
            tl.store(
                mlp_input_ptr + row * hidden + h_offsets,
                mlp_input.to(tl.bfloat16),
                mask=h_mask,
            )


@triton.jit
def _prefix_post_ffn_norm_residual_kernel(
    mlp_out_ptr,
    residual_ptr,
    post_ffn_norm_weight_ptr,
    layer_out_ptr,
    rows: tl.constexpr,
    hidden: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    for row in range(pid, rows, tl.num_programs(0)):
        mlp_sq_sum = tl.zeros((), dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            h_offsets = h_start + offs
            mlp_out = tl.load(
                mlp_out_ptr + row * hidden + h_offsets,
                mask=h_offsets < hidden,
                other=0.0,
            ).to(tl.float32)
            mlp_sq_sum += tl.sum(mlp_out * mlp_out, axis=0)
        rms = tl.rsqrt(mlp_sq_sum / hidden + eps)

        for h_start in range(0, hidden, BLOCK_H):
            h_offsets = h_start + offs
            h_mask = h_offsets < hidden
            mlp_out = tl.load(
                mlp_out_ptr + row * hidden + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            post_w = tl.load(
                post_ffn_norm_weight_ptr + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            mlp_normed = mlp_out * rms * (1.0 + post_w)
            residual = tl.load(
                residual_ptr + row * hidden + h_offsets,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                layer_out_ptr + row * hidden + h_offsets,
                (residual + mlp_normed).to(tl.bfloat16),
                mask=h_mask,
            )


@triton.jit
def _geglu_gate_up_kernel(
    x_ptr,
    gate_weight_ptr,
    up_weight_ptr,
    hidden_out_ptr,
    rows: tl.constexpr,
    hidden: tl.constexpr,
    intermediate: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(intermediate, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid - pid_m * grid_n

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    m_mask = m_offsets < rows
    n_mask = n_offsets < intermediate

    gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, hidden, BLOCK_K):
        k = k_start + k_offsets
        k_mask = k < hidden
        x = tl.load(
            x_ptr + m_offsets[:, None] * hidden + k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        gate_w = tl.load(
            gate_weight_ptr + k[:, None] * intermediate + n_offsets[None, :],
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        up_w = tl.load(
            up_weight_ptr + k[:, None] * intermediate + n_offsets[None, :],
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        gate_acc = tl.dot(x, gate_w, gate_acc)
        up_acc = tl.dot(x, up_w, up_acc)

    out = _geglu_tanh_approx(gate_acc, up_acc)
    tl.store(
        hidden_out_ptr + m_offsets[:, None] * intermediate + n_offsets[None, :],
        out.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _mlp_down_kernel(
    hidden_ptr,
    down_weight_ptr,
    out_ptr,
    rows: tl.constexpr,
    intermediate: tl.constexpr,
    hidden: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(hidden, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid - pid_m * grid_n

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    m_mask = m_offsets < rows
    n_mask = n_offsets < hidden

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, intermediate, BLOCK_K):
        k = k_start + k_offsets
        k_mask = k < intermediate
        x = tl.load(
            hidden_ptr + m_offsets[:, None] * intermediate + k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            down_weight_ptr + k[:, None] * hidden + n_offsets[None, :],
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(x, w, acc)
    tl.store(
        out_ptr + m_offsets[:, None] * hidden + n_offsets[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _suffix_qk_logits_kernel(
    query_ptr,
    prefix_key_ptr,
    suffix_key_ptr,
    prefix_visible_mask_ptr,
    logits_ptr,
    batch_size: tl.constexpr,
    prefix_len: tl.constexpr,
    seq_len: tl.constexpr,
    max_kv_len: tl.constexpr,
    total_kv_len: tl.constexpr,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    kv_blocks = tl.cdiv(total_kv_len, BLOCK_N)
    q_blocks = tl.cdiv(seq_len, BLOCK_M)
    pid_k = pid % kv_blocks
    pid_q = (pid // kv_blocks) % q_blocks
    q_head = (pid // (kv_blocks * q_blocks)) % q_heads
    batch = pid // (kv_blocks * q_blocks * q_heads)
    kv_head = q_head // (q_heads // kv_heads)

    q_offsets = pid_q * BLOCK_M + tl.arange(0, BLOCK_M)
    k_offsets = pid_k * BLOCK_N + tl.arange(0, BLOCK_N)
    d_offsets = tl.arange(0, BLOCK_D)

    q_mask = q_offsets < seq_len
    k_valid = k_offsets < total_kv_len
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for d_start in range(0, head_dim, BLOCK_D):
        d = d_start + d_offsets
        d_mask = d < head_dim
        q = tl.load(
            query_ptr
            + (
                ((batch * q_heads + q_head) * seq_len + q_offsets[:, None]) * head_dim
                + d[None, :]
            ),
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        prefix_k = tl.load(
            prefix_key_ptr
            + (
                ((batch * kv_heads + kv_head) * prefix_len + k_offsets[:, None])
                * head_dim
                + d[None, :]
            ),
            mask=(k_offsets[:, None] < prefix_len) & d_mask[None, :],
            other=0.0,
        )
        suffix_offsets = k_offsets - prefix_len
        suffix_k = tl.load(
            suffix_key_ptr
            + (
                ((batch * kv_heads + kv_head) * seq_len + suffix_offsets[:, None])
                * head_dim
                + d[None, :]
            ),
            mask=(k_offsets[:, None] >= prefix_len)
            & (k_offsets[:, None] < total_kv_len)
            & d_mask[None, :],
            other=0.0,
        )
        k = prefix_k + suffix_k
        acc = tl.dot(q, tl.trans(k), acc)

    acc *= scale
    prefix_visible = tl.load(
        prefix_visible_mask_ptr + batch * prefix_len + k_offsets,
        mask=k_offsets < prefix_len,
        other=0,
    )
    k_visible = tl.where(k_offsets < prefix_len, prefix_visible != 0, True) & k_valid
    acc = tl.where(k_visible[None, :], acc, -3.4028234663852886e38)
    tl.store(
        logits_ptr
        + (
            ((batch * q_heads + q_head) * seq_len + q_offsets[:, None]) * max_kv_len
            + k_offsets[None, :]
        ),
        acc,
        mask=q_mask[:, None] & k_valid[None, :],
    )


@triton.jit
def _suffix_softmax_kernel(
    logits_ptr,
    probs_ptr,
    batch_size: tl.constexpr,
    seq_len: tl.constexpr,
    max_kv_len: tl.constexpr,
    total_kv_len: tl.constexpr,
    q_heads: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    q_blocks = tl.cdiv(seq_len, BLOCK_M)
    pid_q = pid % q_blocks
    q_head = (pid // q_blocks) % q_heads
    batch = pid // (q_blocks * q_heads)

    q_offsets = pid_q * BLOCK_M + tl.arange(0, BLOCK_M)
    k_offsets = tl.arange(0, BLOCK_K)
    q_mask = q_offsets < seq_len
    k_mask = k_offsets < total_kv_len
    vals = tl.load(
        logits_ptr
        + (
            ((batch * q_heads + q_head) * seq_len + q_offsets[:, None]) * max_kv_len
            + k_offsets[None, :]
        ),
        mask=q_mask[:, None] & k_mask[None, :],
        other=-3.4028234663852886e38,
    ).to(tl.float32)
    vals = tl.exp(vals - tl.max(vals, axis=1, keep_dims=True))
    denom = tl.sum(vals, axis=1, keep_dims=True)
    probs = vals / denom
    tl.store(
        probs_ptr
        + (
            ((batch * q_heads + q_head) * seq_len + q_offsets[:, None]) * max_kv_len
            + k_offsets[None, :]
        ),
        probs.to(tl.bfloat16),
        mask=q_mask[:, None] & k_mask[None, :],
    )


@triton.jit
def _suffix_attn_value_kernel(
    probs_ptr,
    prefix_value_ptr,
    suffix_value_ptr,
    out_ptr,
    out_scale_ptr,
    batch_size: tl.constexpr,
    prefix_len: tl.constexpr,
    seq_len: tl.constexpr,
    max_kv_len: tl.constexpr,
    total_kv_len: tl.constexpr,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    d_blocks = tl.cdiv(head_dim, BLOCK_N)
    q_blocks = tl.cdiv(seq_len, BLOCK_M)
    pid_d = pid % d_blocks
    pid_q = (pid // d_blocks) % q_blocks
    q_head = (pid // (d_blocks * q_blocks)) % q_heads
    batch = pid // (d_blocks * q_blocks * q_heads)
    kv_head = q_head // (q_heads // kv_heads)

    q_offsets = pid_q * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offsets = pid_d * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    q_mask = q_offsets < seq_len
    d_mask = d_offsets < head_dim
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, total_kv_len, BLOCK_K):
        k = k_start + k_offsets
        k_valid = k < total_kv_len
        probs = tl.load(
            probs_ptr
            + (
                ((batch * q_heads + q_head) * seq_len + q_offsets[:, None]) * max_kv_len
                + k[None, :]
            ),
            mask=q_mask[:, None] & k_valid[None, :],
            other=0.0,
        )
        prefix_v = tl.load(
            prefix_value_ptr
            + (
                ((batch * kv_heads + kv_head) * prefix_len + k[:, None]) * head_dim
                + d_offsets[None, :]
            ),
            mask=(k[:, None] < prefix_len) & d_mask[None, :],
            other=0.0,
        )
        suffix_offsets = k - prefix_len
        suffix_v = tl.load(
            suffix_value_ptr
            + (
                ((batch * kv_heads + kv_head) * seq_len + suffix_offsets[:, None])
                * head_dim
                + d_offsets[None, :]
            ),
            mask=(k[:, None] >= prefix_len)
            & (k[:, None] < total_kv_len)
            & d_mask[None, :],
            other=0.0,
        )
        value = prefix_v + suffix_v
        acc = tl.dot(probs, value, acc)

    out_offsets = (
        (batch * seq_len + q_offsets[:, None]) * q_heads + q_head
    ) * head_dim + d_offsets[None, :]
    if QUANTIZE:
        # One scale per [token, BLOCK_N] K group. This keeps quantization in
        # the attention-value kernel while allowing O projection to restore
        # each group's contribution independently.
        absmax = tl.maximum(tl.max(tl.abs(acc), axis=1), 1.0e-8)
        activation_scale = absmax / 127.0
        quantized = tl_rint(acc / activation_scale[:, None])
        quantized = tl.maximum(-127.0, tl.minimum(127.0, quantized))
        tl.store(
            out_ptr + out_offsets,
            quantized.to(tl.int8),
            mask=q_mask[:, None] & d_mask[None, :],
        )
        scale_group = q_head * d_blocks + pid_d
        tl.store(
            out_scale_ptr
            + (batch * seq_len + q_offsets) * (q_heads * d_blocks)
            + scale_group,
            activation_scale,
            mask=q_mask,
        )
    else:
        tl.store(
            out_ptr + out_offsets,
            acc.to(tl.bfloat16),
            mask=q_mask[:, None] & d_mask[None, :],
        )

"""Stable native ABI over local shared kernels; no OpenDM build dependency."""

import triton
import triton.language as tl
from dm05_common_kernels import (
    _attn_postnorm_residual_prenorm_kernel as _attn_postnorm_residual_prenorm_kernel,
    _geglu_gate_up_kernel as _geglu_gate_up_kernel,
    _input_adarmsnorm_kernel as _input_adarmsnorm_kernel,
    _mlp_down_kernel as _mlp_down_kernel,
    _post_ffn_norm_residual_kernel as _post_ffn_norm_residual_kernel,
    _prefix_image_merge_kernel as _prefix_image_merge_kernel,
    _prefix_post_ffn_norm_residual_kernel as _prefix_post_ffn_norm_residual_kernel,
    _suffix_qk_logits_kernel as _suffix_qk_logits_kernel,
    _suffix_softmax_kernel as _suffix_softmax_kernel,
    _qkv_qknorm_rope_split_kernel as _qkv_qknorm_rope_split_kernel,
    _prefix_attn_postnorm_residual_prenorm_kernel as _prefix_attn_postnorm_residual_prenorm_kernel,
    _suffix_attn_value_kernel as _value,
)


@triton.jit
def _suffix_attn_value_kernel(
    probs,
    prefix,
    suffix,
    out,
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
):
    _value(
        probs,
        prefix,
        suffix,
        out,
        out,
        batch_size,
        prefix_len,
        seq_len,
        max_kv_len,
        total_kv_len,
        q_heads,
        kv_heads,
        head_dim,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        False,
    )

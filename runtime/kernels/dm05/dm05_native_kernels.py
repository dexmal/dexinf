"""Triton kernels compiled ahead of time for the standalone native runtime.

This module is a build-time input only.  Production inference loads the
generated CUDA cubins through the CUDA Driver API and does not import Python or
Triton.
"""

import triton
import triton.language as tl


@triton.jit
def _embedding_lookup_kernel(
    input_ids_ptr,
    embedding_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    token_id = tl.load(input_ids_ptr + row)
    token_id = tl.where(
        (token_id >= 0) & (token_id < VOCAB_SIZE), token_id, 0
    )
    hidden_offsets = tl.arange(0, BLOCK_H)
    for hidden_start in range(0, HIDDEN_SIZE, BLOCK_H):
        hidden = hidden_start + hidden_offsets
        mask = hidden < HIDDEN_SIZE
        value = tl.load(
            embedding_ptr + token_id * HIDDEN_SIZE + hidden,
            mask=mask,
            other=0.0,
        )
        # Gemma3 downcasts sqrt(2560) to BF16 before scaling token embeddings.
        value *= 50.5
        tl.store(output_ptr + row * HIDDEN_SIZE + hidden, value, mask=mask)


@triton.jit
def _rmsnorm_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    program = tl.program_id(0)
    hidden_offsets = tl.arange(0, BLOCK_H)
    for row in range(program, ROWS, tl.num_programs(0)):
        square_sum = tl.zeros((), dtype=tl.float32)
        for hidden_start in range(0, HIDDEN_SIZE, BLOCK_H):
            hidden = hidden_start + hidden_offsets
            value = tl.load(
                input_ptr + row * HIDDEN_SIZE + hidden,
                mask=hidden < HIDDEN_SIZE,
                other=0.0,
            ).to(tl.float32)
            square_sum += tl.sum(value * value, axis=0)
        inverse_rms = tl.rsqrt(square_sum / HIDDEN_SIZE + EPS)
        for hidden_start in range(0, HIDDEN_SIZE, BLOCK_H):
            hidden = hidden_start + hidden_offsets
            mask = hidden < HIDDEN_SIZE
            value = tl.load(
                input_ptr + row * HIDDEN_SIZE + hidden,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            weight = tl.load(
                weight_ptr + hidden,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            output = value * inverse_rms * (1.0 + weight)
            tl.store(
                output_ptr + row * HIDDEN_SIZE + hidden,
                output.to(tl.bfloat16),
                mask=mask,
            )


@triton.jit
def _convert_kernel(
    input_ptr,
    output_ptr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < ELEMENTS
    value = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, value, mask=mask)


@triton.jit
def _bias_add_kernel(
    input_ptr,
    bias_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    mask = (row < ROWS) & (columns < COLS)
    value = tl.load(
        input_ptr + row * COLS + columns,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    bias = tl.load(bias_ptr + columns, mask=columns < COLS, other=0.0).to(
        tl.float32
    )
    tl.store(output_ptr + row * COLS + columns, value + bias, mask=mask)


@triton.jit
def _bias_silu_kernel(
    input_ptr,
    bias_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    mask = (row < ROWS) & (columns < COLS)
    value = tl.load(
        input_ptr + row * COLS + columns,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    bias = tl.load(bias_ptr + columns, mask=columns < COLS, other=0.0).to(
        tl.float32
    )
    value += bias
    tl.store(
        output_ptr + row * COLS + columns,
        value * tl.sigmoid(value),
        mask=mask,
    )


@triton.jit
def _elementwise_add_kernel(
    left_ptr,
    right_ptr,
    output_ptr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < ELEMENTS
    left = tl.load(left_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    right = tl.load(right_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(output_ptr + offsets, left + right, mask=mask)


@triton.jit
def _final_adarmsnorm_kernel(
    input_ptr,
    modulation_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    hidden = tl.arange(0, BLOCK_H)
    mask = (row < ROWS) & (hidden < HIDDEN_SIZE)
    value = tl.load(
        input_ptr + row * HIDDEN_SIZE + hidden,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    inverse_rms = tl.rsqrt(tl.sum(value * value, axis=0) / HIDDEN_SIZE + EPS)
    scale = tl.load(
        modulation_ptr + hidden,
        mask=hidden < HIDDEN_SIZE,
        other=0.0,
    ).to(tl.float32)
    shift = tl.load(
        modulation_ptr + HIDDEN_SIZE + hidden,
        mask=hidden < HIDDEN_SIZE,
        other=0.0,
    ).to(tl.float32)
    output = value * inverse_rms * (1.0 + scale) + shift
    tl.store(output_ptr + row * HIDDEN_SIZE + hidden, output, mask=mask)


@triton.jit
def _euler_bias_mask_kernel(
    linear_update_ptr,
    bias_ptr,
    action_mask_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    ACTION_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    elements = ROWS * ACTION_DIM
    mask = offsets < elements
    action = offsets % ACTION_DIM
    value = tl.load(linear_update_ptr + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    bias = tl.load(bias_ptr + action, mask=mask, other=0.0).to(tl.float32)
    action_mask = tl.load(
        action_mask_ptr + action, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(
        output_ptr + offsets,
        (value - 0.1 * bias) * action_mask,
        mask=mask,
    )


@triton.jit
def _snapflow_update_kernel(
    linear_velocity_ptr,
    bias_ptr,
    current_action_ptr,
    action_mask_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    ACTION_DIM: tl.constexpr,
    VELOCITY_CLIP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Strict SnapFlow v2 update: x_0 = (x_1 - clamp(v, +/-20)) * mask."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    elements = ROWS * ACTION_DIM
    mask = offsets < elements
    action = offsets % ACTION_DIM
    linear = tl.load(
        linear_velocity_ptr + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    bias = tl.load(bias_ptr + action, mask=mask, other=0.0).to(tl.float32)
    # Match the BF16 action_out_proj boundary before clamp/update.
    velocity = (linear + bias).to(tl.bfloat16).to(tl.float32)
    velocity = tl.maximum(tl.minimum(velocity, VELOCITY_CLIP), -VELOCITY_CLIP)
    current = tl.load(
        current_action_ptr + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    action_mask = tl.load(
        action_mask_ptr + action, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(output_ptr + offsets, (current - velocity) * action_mask, mask=mask)


@triton.jit
def _prefix_gqa_attention_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    key_valid_ptr,
    token_type_ptr,
    image_group_ptr,
    block_metadata_ptr,
    output_ptr,
    SEQ_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FLEX_BLOCK_M: tl.constexpr,
    FLEX_BLOCK_N: tl.constexpr,
):
    """Portable native fallback using packed sparse-block metadata.

    The production b704 path uses the separately generated vendor
    FlexAttention cubins.  This stable 8-pointer ABI remains available for the
    other fixed buckets and intentionally consumes the legacy i8/i32 masks.
    """
    query_block = tl.program_id(0)
    query_head = tl.program_id(1)
    kv_head = query_head // (Q_HEADS // KV_HEADS)

    query_offsets = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    head_offsets = tl.arange(0, HEAD_DIM)
    query_base = query_head * SEQ_LEN * HEAD_DIM
    query_ptrs = (
        query_ptr
        + query_base
        + query_offsets[:, None] * HEAD_DIM
        + head_offsets[None, :]
    )
    query = tl.load(
        query_ptrs,
        mask=query_offsets[:, None] < SEQ_LEN,
        other=0.0,
    )

    query_absolute = query_offsets.to(tl.int64)
    query_in_bounds = query_absolute < SEQ_LEN
    query_safe = tl.where(query_in_bounds, query_absolute, 0)
    query_type = tl.load(token_type_ptr + query_safe)
    query_type = tl.where(query_in_bounds, query_type, 0)
    query_group = tl.load(image_group_ptr + query_safe)
    query_group = tl.where(query_in_bounds, query_group, -1)

    # FlexAttention's generated kernel uses base-2 online softmax.
    log2e = 1.44269504
    # Flex applies the model scale and its base-2 softmax conversion as two
    # distinct float32 multiplies.  Preserve that rounding boundary.
    qk_scale = 0.0625
    row_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    row_sum = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    query_blocks = (SEQ_LEN + FLEX_BLOCK_M - 1) // FLEX_BLOCK_M
    key_blocks = (SEQ_LEN + FLEX_BLOCK_N - 1) // FLEX_BLOCK_N
    partial_count_ptr = block_metadata_ptr
    full_count_ptr = partial_count_ptr + query_blocks
    partial_index_ptr = full_count_ptr + query_blocks
    full_index_ptr = partial_index_ptr + query_blocks * key_blocks
    metadata_query_block = query_block // (FLEX_BLOCK_M // BLOCK_M)
    partial_count = tl.load(partial_count_ptr + metadata_query_block)
    full_count = tl.load(full_count_ptr + metadata_query_block)
    metadata_row = metadata_query_block * key_blocks
    key_base = kv_head * SEQ_LEN * HEAD_DIM

    # Traverse the same sparse block order as FlexAttention.  This fallback is
    # not the byte-exact b704 implementation and is kept off that code path.
    sparse_kv_multiple = FLEX_BLOCK_N // BLOCK_N
    max_key_tiles = (SEQ_LEN + BLOCK_N - 1) // BLOCK_N

    partial_indices = partial_index_ptr + metadata_row
    partial_kv_start = tl.load(partial_indices) * FLEX_BLOCK_N
    partial_block_n_end = tl.minimum(
        partial_count * sparse_kv_multiple, max_key_tiles
    )
    partial_kv_offset = 0
    for start_n in range(0, partial_block_n_end):
        key_offsets = (
            partial_kv_start + partial_kv_offset + tl.arange(0, BLOCK_N)
        )
        key_ptrs = (
            key_ptr
            + key_base
            + key_offsets[:, None] * HEAD_DIM
            + head_offsets[None, :]
        )
        key = tl.load(
            key_ptrs,
            mask=key_offsets[:, None] < SEQ_LEN,
            other=0.0,
        )
        key = tl.trans(key).to(query.dtype)

        scores = tl.dot(query, key, input_precision="ieee")
        scores *= qk_scale
        key_valid = tl.load(
            key_valid_ptr + key_offsets,
            mask=key_offsets < SEQ_LEN,
            other=0,
        )
        key_in_bounds = key_offsets < SEQ_LEN
        key_safe = tl.where(key_in_bounds, key_offsets, 0)
        key_type = tl.load(token_type_ptr + key_safe)
        key_type = tl.where(key_in_bounds, key_type, 0)
        key_group = tl.load(image_group_ptr + key_safe)
        key_group = tl.where(key_in_bounds, key_group, -1)
        # Every fixed Prefix bucket is shorter than Gemma3's 4096-token window.
        causal = (
            key_offsets[None, :].to(tl.int64)
            > query_absolute[:, None] - 4096
        ) & (
            query_absolute[:, None]
            >= key_offsets[None, :].to(tl.int64)
        )
        same_image = (
            (query_type[:, None] == 1)
            & (key_type[None, :] == 1)
            & (query_group[:, None] == key_group[None, :])
        )
        visible = (key_valid[None, :] != 0) & (causal | same_image)
        scores = tl.where(visible, scores, -float("inf"))
        scores *= log2e

        block_max = tl.maximum(row_max, tl.max(scores, axis=1))
        safe_block_max = tl.where(
            block_max == -float("inf"), 0.0, block_max
        )
        correction = tl.math.exp2(row_max - safe_block_max)
        probability = tl.math.exp2(scores - safe_block_max[:, None])
        row_sum = row_sum * correction + tl.sum(probability, axis=1)
        accumulator = accumulator * correction[:, None]

        value_ptrs = (
            value_ptr
            + key_base
            + key_offsets[:, None] * HEAD_DIM
            + head_offsets[None, :]
        )
        value = tl.load(
            value_ptrs,
            mask=key_offsets[:, None] < SEQ_LEN,
            other=0.0,
        )
        accumulator = tl.dot(
            probability.to(tl.bfloat16),
            value.to(query.dtype),
            accumulator,
            input_precision="ieee",
        )
        row_max = block_max

        current_index = start_n // sparse_kv_multiple
        current_block = tl.load(
            partial_indices + current_index,
            eviction_policy="evict_last",
        )
        next_block = tl.load(
            partial_indices + current_index + 1,
            mask=current_index + 1 < partial_count,
            eviction_policy="evict_last",
        )
        needs_jump = (start_n + 1) % sparse_kv_multiple == 0
        jump = (
            (next_block - current_block) * FLEX_BLOCK_N
            - (sparse_kv_multiple - 1) * BLOCK_N
        )
        offset = jump * needs_jump + (1 - needs_jump) * BLOCK_N
        partial_kv_offset += offset

    full_indices = full_index_ptr + metadata_row
    full_kv_start = tl.load(full_indices) * FLEX_BLOCK_N
    full_block_n_end = tl.minimum(
        full_count * sparse_kv_multiple, max_key_tiles
    )
    full_kv_offset = 0
    for start_n in range(0, full_block_n_end):
        key_offsets = full_kv_start + full_kv_offset + tl.arange(0, BLOCK_N)
        key_ptrs = (
            key_ptr
            + key_base
            + key_offsets[:, None] * HEAD_DIM
            + head_offsets[None, :]
        )
        key = tl.load(
            key_ptrs,
            mask=key_offsets[:, None] < SEQ_LEN,
            other=0.0,
        )
        key = tl.trans(key).to(query.dtype)

        scores = tl.dot(query, key, input_precision="ieee")
        scores *= qk_scale
        scores *= log2e
        block_max = tl.maximum(row_max, tl.max(scores, axis=1))
        safe_block_max = tl.where(
            block_max == -float("inf"), 0.0, block_max
        )
        correction = tl.math.exp2(row_max - safe_block_max)
        probability = tl.math.exp2(scores - safe_block_max[:, None])
        row_sum = row_sum * correction + tl.sum(probability, axis=1)
        accumulator = accumulator * correction[:, None]

        value_ptrs = (
            value_ptr
            + key_base
            + key_offsets[:, None] * HEAD_DIM
            + head_offsets[None, :]
        )
        value = tl.load(
            value_ptrs,
            mask=key_offsets[:, None] < SEQ_LEN,
            other=0.0,
        )
        accumulator = tl.dot(
            probability.to(tl.bfloat16),
            value.to(query.dtype),
            accumulator,
            input_precision="ieee",
        )
        row_max = block_max

        current_index = start_n // sparse_kv_multiple
        current_block = tl.load(
            full_indices + current_index,
            eviction_policy="evict_last",
        )
        next_block = tl.load(
            full_indices + current_index + 1,
            mask=current_index + 1 < full_count,
            eviction_policy="evict_last",
        )
        needs_jump = (start_n + 1) % sparse_kv_multiple == 0
        jump = (
            (next_block - current_block) * FLEX_BLOCK_N
            - (sparse_kv_multiple - 1) * BLOCK_N
        )
        offset = jump * needs_jump + (1 - needs_jump) * BLOCK_N
        full_kv_offset += offset

    denominator = tl.where(row_sum == 0.0, 1.0, row_sum)
    output = accumulator / denominator[:, None]
    output_ptrs = (
        output_ptr
        + (query_offsets[:, None] * Q_HEADS + query_head) * HEAD_DIM
        + head_offsets[None, :]
    )
    tl.store(
        output_ptrs,
        output,
        mask=query_offsets[:, None] < SEQ_LEN,
    )


@triton.jit
def _prefix_attention_head_to_token_kernel(
    input_ptr,
    output_ptr,
    SEQ_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < ELEMENTS
    dimension = offsets % HEAD_DIM
    token = (offsets // HEAD_DIM) % SEQ_LEN
    head = offsets // (HEAD_DIM * SEQ_LEN)
    output_offsets = (token * HEADS + head) * HEAD_DIM + dimension
    value = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + output_offsets, value, mask=mask)


__all__ = [name for name in globals() if name.startswith("_") and name.endswith("_kernel")]

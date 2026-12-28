#include "dm05_flex_block_metadata.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace dm05::flex_attention {

BlockMetadataLayout MetadataLayout(std::size_t sequence_length) {
    if (sequence_length == 0) {
        throw std::invalid_argument("FlexAttention sequence length must be positive");
    }
    const std::size_t blocks = (sequence_length + kBlockSize - 1U) / kBlockSize;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("FlexAttention block count exceeds int32");
    }
    BlockMetadataLayout layout;
    constexpr std::size_t kPointerAlignmentElements = 16U / sizeof(std::int32_t);
    const auto align_pointer = [=](std::size_t elements) {
        return (elements + kPointerAlignmentElements - 1U) / kPointerAlignmentElements *
               kPointerAlignmentElements;
    };
    layout.query_blocks = blocks;
    layout.key_blocks = blocks;
    layout.full_count_offset = align_pointer(layout.query_blocks);
    layout.partial_index_offset = align_pointer(layout.full_count_offset + layout.query_blocks);
    layout.full_index_offset =
        align_pointer(layout.partial_index_offset + layout.query_blocks * layout.key_blocks);
    layout.elements = layout.full_index_offset + layout.query_blocks * layout.key_blocks;
    return layout;
}

BlockMetadataLayout NativeMetadataLayout(std::size_t sequence_length) {
    if (sequence_length == 0) {
        throw std::invalid_argument("native attention sequence length must be positive");
    }
    const std::size_t blocks = (sequence_length + kBlockSize - 1U) / kBlockSize;
    BlockMetadataLayout layout;
    layout.query_blocks = blocks;
    layout.key_blocks = blocks;
    layout.full_count_offset = blocks;
    layout.partial_index_offset = 2U * blocks;
    layout.full_index_offset = layout.partial_index_offset + blocks * blocks;
    layout.elements = layout.full_index_offset + blocks * blocks;
    return layout;
}

std::vector<std::int32_t> BuildBlockMetadata(std::size_t sequence_length,
                                             std::span<const std::int8_t> key_valid,
                                             std::span<const std::int8_t> token_type,
                                             std::span<const std::int32_t> image_group) {
    if (key_valid.size() != sequence_length || token_type.size() != sequence_length ||
        image_group.size() != sequence_length) {
        throw std::invalid_argument("FlexAttention metadata inputs must match the sequence length");
    }
    const BlockMetadataLayout layout = MetadataLayout(sequence_length);
    std::vector<std::int32_t> metadata(layout.elements, 0);

    for (std::size_t query_block = 0; query_block < layout.query_blocks; ++query_block) {
        const std::size_t query_begin = query_block * kBlockSize;
        const std::size_t query_end = std::min(query_begin + kBlockSize, sequence_length);
        std::size_t partial_count = 0;
        std::size_t full_count = 0;
        std::vector<bool> partial_selected(layout.key_blocks, false);
        std::vector<bool> full_selected(layout.key_blocks, false);

        for (std::size_t key_block = 0; key_block < layout.key_blocks; ++key_block) {
            const std::size_t key_begin = key_block * kBlockSize;
            const std::size_t key_end = std::min(key_begin + kBlockSize, sequence_length);
            bool any_visible = false;
            // Flex never labels an incomplete edge block as full, even when every
            // in-bounds element is visible.
            bool all_visible =
                query_end - query_begin == kBlockSize && key_end - key_begin == kBlockSize;

            for (std::size_t query = query_begin; query < query_end; ++query) {
                for (std::size_t key = key_begin; key < key_end; ++key) {
                    const bool same_image = token_type[query] == 1 && token_type[key] == 1 &&
                                            image_group[query] == image_group[key];
                    const bool visible = key_valid[key] != 0 && (query >= key || same_image);
                    any_visible = any_visible || visible;
                    all_visible = all_visible && visible;
                }
            }

            if (all_visible) {
                metadata[layout.full_index_offset + query_block * layout.key_blocks + full_count] =
                    static_cast<std::int32_t>(key_block);
                full_selected[key_block] = true;
                ++full_count;
            } else if (any_visible) {
                metadata[layout.partial_index_offset + query_block * layout.key_blocks +
                         partial_count] = static_cast<std::int32_t>(key_block);
                partial_selected[key_block] = true;
                ++partial_count;
            }
        }
        // create_block_mask keeps a stable argsort permutation in each row: all
        // selected blocks in ascending order, followed by every unselected block
        // in ascending order.  The loop count normally hides the tail, but the
        // generated Flex kernel still issues a masked lookahead load from it.
        std::size_t partial_tail = partial_count;
        std::size_t full_tail = full_count;
        for (std::size_t key_block = 0; key_block < layout.key_blocks; ++key_block) {
            if (!partial_selected[key_block]) {
                metadata[layout.partial_index_offset + query_block * layout.key_blocks +
                         partial_tail] = static_cast<std::int32_t>(key_block);
                ++partial_tail;
            }
            if (!full_selected[key_block]) {
                metadata[layout.full_index_offset + query_block * layout.key_blocks + full_tail] =
                    static_cast<std::int32_t>(key_block);
                ++full_tail;
            }
        }
        metadata[layout.partial_count_offset + query_block] =
            static_cast<std::int32_t>(partial_count);
        metadata[layout.full_count_offset + query_block] = static_cast<std::int32_t>(full_count);
    }
    return metadata;
}

std::vector<std::int32_t> BuildNativeBlockMetadata(std::size_t sequence_length,
                                                   std::span<const std::int8_t> key_valid,
                                                   std::span<const std::int8_t> token_type,
                                                   std::span<const std::int32_t> image_group) {
    const auto flex = BuildBlockMetadata(sequence_length, key_valid, token_type, image_group);
    const auto flex_layout = MetadataLayout(sequence_length);
    const auto native_layout = NativeMetadataLayout(sequence_length);
    std::vector<std::int32_t> native(native_layout.elements, 0);
    std::copy_n(flex.begin() + flex_layout.partial_count_offset, flex_layout.query_blocks,
                native.begin() + native_layout.partial_count_offset);
    std::copy_n(flex.begin() + flex_layout.full_count_offset, flex_layout.query_blocks,
                native.begin() + native_layout.full_count_offset);
    const std::size_t indices = flex_layout.query_blocks * flex_layout.key_blocks;
    std::copy_n(flex.begin() + flex_layout.partial_index_offset, indices,
                native.begin() + native_layout.partial_index_offset);
    std::copy_n(flex.begin() + flex_layout.full_index_offset, indices,
                native.begin() + native_layout.full_index_offset);
    return native;
}

} // namespace dm05::flex_attention

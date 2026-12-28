// PI0.5 LIBERO attention layout for the compile-time prefix and ten actions.
// The 968-token control is 3*256 image + 200 text slots; the 712-token
// candidate physically removes the always-masked third image's 256 slots.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "prefix_geometry.h"

namespace {
constexpr int kPrefix = pi05::kPrefixTokens;
constexpr int kActions = pi05::kActionTokens;
constexpr float kMasked = -2.3819763e38f;

void Error(char* target, std::size_t capacity, const char* message) {
    if (target && capacity)
        std::snprintf(target, capacity, "%s", message);
}
} // namespace

extern "C" int pi05_libero_prefix_layout_generate(const std::uint8_t* prefix_mask,
                                                  std::int32_t* prefix_positions,
                                                  std::int32_t* suffix_positions,
                                                  float* prefix_attention_mask,
                                                  float* suffix_attention_mask, char* error,
                                                  std::size_t error_capacity) {
    if (!prefix_mask || !prefix_positions || !suffix_positions || !prefix_attention_mask ||
        !suffix_attention_mask) {
        Error(error, error_capacity, "Null PI0.5 LIBERO layout buffer");
        return 1;
    }
    int valid = 0;
    for (int i = 0; i < kPrefix; ++i) {
        if (prefix_mask[i] > 1) {
            Error(error, error_capacity, "PI0.5 prefix mask must be binary");
            return 2;
        }
        valid += prefix_mask[i];
        prefix_positions[i] = valid - 1;
    }
    for (int query = 0; query < kPrefix; ++query) {
        for (int key = 0; key < kPrefix; ++key) {
            prefix_attention_mask[query * kPrefix + key] =
                prefix_mask[query] && prefix_mask[key] ? 0.0f : kMasked;
        }
    }
    for (int query = 0; query < kActions; ++query) {
        suffix_positions[query] = valid + query;
        for (int key = 0; key < kPrefix; ++key) {
            suffix_attention_mask[query * (kPrefix + kActions) + key] =
                prefix_mask[key] ? 0.0f : kMasked;
        }
        for (int key = 0; key < kActions; ++key) {
            suffix_attention_mask[query * (kPrefix + kActions) + kPrefix + key] = 0.0f;
        }
    }
    return 0;
}

// The expert needs only ten mask rows. Avoid constructing and discarding the
// quadratic Prefix mask a second time at every policy request.
extern "C" int pi05_libero_suffix_layout_generate(const std::uint8_t* prefix_mask,
                                                  std::int32_t* suffix_positions,
                                                  float* suffix_attention_mask, char* error,
                                                  std::size_t error_capacity) {
    if (!prefix_mask || !suffix_positions || !suffix_attention_mask) {
        Error(error, error_capacity, "Null PI0.5 suffix layout buffer");
        return 1;
    }
    int valid = 0;
    for (int i = 0; i < kPrefix; ++i) {
        if (prefix_mask[i] > 1) {
            Error(error, error_capacity, "PI0.5 prefix mask must be binary");
            return 2;
        }
        valid += prefix_mask[i];
    }
    for (int query = 0; query < kActions; ++query) {
        suffix_positions[query] = valid + query;
        for (int key = 0; key < kPrefix; ++key)
            suffix_attention_mask[query * (kPrefix + kActions) + key] =
                prefix_mask[key] ? 0.0f : kMasked;
        for (int key = 0; key < kActions; ++key)
            suffix_attention_mask[query * (kPrefix + kActions) + kPrefix + key] = 0.0f;
    }
    return 0;
}

extern "C" int pi05_libero_prefix_layout_prefix_tokens() {
    return pi05::kPrefixTokens;
}

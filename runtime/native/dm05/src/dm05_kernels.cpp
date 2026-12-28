#include "dm05_kernels.h"
#include "dm05_flex_b704_driver.h"

#include "dexinf/cuda/context.h"

#include <array>
#include <mutex>
#include <stdexcept>
#include <string>

extern "C" {
#include "dm05_robotwin_action_input_bias_linked.h"
#include "dm05_robotwin_action_snapflow_update_linked.h"
#include "dm05_robotwin_suffix_final_adarmsnorm_linked.h"
#include "dm05_robotwin_action_euler_bias_mask_linked.h"
#include "dm05_robotwin_suffix_input_adarmsnorm_linked.h"
#include "dm05_robotwin_suffix_qkv_qknorm_rope_linked.h"
#include "dm05_robotwin_suffix_attn_postnorm_residual_prenorm_linked.h"
#include "dm05_robotwin_suffix_geglu_gate_up_linked.h"
#include "dm05_robotwin_suffix_mlp_down_linked.h"
#include "dm05_robotwin_suffix_post_ffn_norm_residual_linked.h"
#include "dm05_robotwin_suffix_qk_logits_b896_linked.h"
#include "dm05_robotwin_suffix_softmax_b896_linked.h"
#include "dm05_robotwin_suffix_attn_value_b896_linked.h"
#include "dm05_robotwin_suffix_qk_logits_b1024_linked.h"
#include "dm05_robotwin_suffix_softmax_b1024_linked.h"
#include "dm05_robotwin_suffix_attn_value_b1024_linked.h"
#include "dm05_action_euler_bias_mask_linked.h"
#include "dm05_action_snapflow_update_linked.h"
#include "dm05_action_input_bias_linked.h"
#include "dm05_modulation_bias_linked.h"
#include "dm05_suffix_attn_postnorm_residual_prenorm_linked.h"
#include "dm05_suffix_final_adarmsnorm_linked.h"
#include "dm05_suffix_geglu_gate_up_linked.h"
#include "dm05_suffix_input_adarmsnorm_linked.h"
#include "dm05_suffix_mlp_down_linked.h"
#include "dm05_suffix_post_ffn_norm_residual_linked.h"
#include "dm05_suffix_qkv_qknorm_rope_linked.h"
#include "dm05_time_bias_silu_linked.h"
#include "dm05_time_add_linked.h"

#include "dm05_prefix_attention_b576_linked.h"
#include "dm05_prefix_attn_postnorm_residual_prenorm_b576_linked.h"
#include "dm05_prefix_bf16_to_fp16_b576_linked.h"
#include "dm05_prefix_embedding_b576_linked.h"
#include "dm05_prefix_fp16_to_bf16_b576_linked.h"
#include "dm05_prefix_image_merge_b576_linked.h"
#include "dm05_prefix_input_rmsnorm_b576_linked.h"
#include "dm05_prefix_post_ffn_norm_residual_b576_linked.h"
#include "dm05_prefix_qkv_qknorm_rope_b576_linked.h"
#include "dm05_suffix_attn_value_b576_linked.h"
#include "dm05_suffix_qk_logits_b576_linked.h"
#include "dm05_suffix_softmax_b576_linked.h"

#include "dm05_prefix_attention_b704_linked.h"
#include "dm05_prefix_attention_head_to_token_b704_linked.h"
#include "dm05_prefix_attn_postnorm_residual_prenorm_b704_linked.h"
#include "dm05_prefix_bf16_to_fp16_b704_linked.h"
#include "dm05_prefix_embedding_b704_linked.h"
#include "dm05_prefix_fp16_to_bf16_b704_linked.h"
#include "dm05_prefix_image_merge_b704_linked.h"
#include "dm05_prefix_input_rmsnorm_b704_linked.h"
#include "dm05_prefix_post_ffn_norm_residual_b704_linked.h"
#include "dm05_prefix_qkv_qknorm_rope_b704_linked.h"
#include "dm05_suffix_attn_value_b704_linked.h"
#include "dm05_suffix_qk_logits_b704_linked.h"
#include "dm05_suffix_softmax_b704_linked.h"

#include "dm05_prefix_attention_b768_linked.h"
#include "dm05_prefix_attn_postnorm_residual_prenorm_b768_linked.h"
#include "dm05_prefix_bf16_to_fp16_b768_linked.h"
#include "dm05_prefix_embedding_b768_linked.h"
#include "dm05_prefix_fp16_to_bf16_b768_linked.h"
#include "dm05_prefix_image_merge_b768_linked.h"
#include "dm05_prefix_input_rmsnorm_b768_linked.h"
#include "dm05_prefix_post_ffn_norm_residual_b768_linked.h"
#include "dm05_prefix_qkv_qknorm_rope_b768_linked.h"
#include "dm05_suffix_attn_value_b768_linked.h"
#include "dm05_suffix_qk_logits_b768_linked.h"
#include "dm05_suffix_softmax_b768_linked.h"

#include "dm05_prefix_attention_b896_linked.h"
#include "dm05_prefix_attn_postnorm_residual_prenorm_b896_linked.h"
#include "dm05_prefix_bf16_to_fp16_b896_linked.h"
#include "dm05_prefix_embedding_b896_linked.h"
#include "dm05_prefix_fp16_to_bf16_b896_linked.h"
#include "dm05_prefix_image_merge_b896_linked.h"
#include "dm05_prefix_input_rmsnorm_b896_linked.h"
#include "dm05_prefix_post_ffn_norm_residual_b896_linked.h"
#include "dm05_prefix_qkv_qknorm_rope_b896_linked.h"
#include "dm05_suffix_attn_value_b896_linked.h"
#include "dm05_suffix_qk_logits_b896_linked.h"
#include "dm05_suffix_softmax_b896_linked.h"

#include "dm05_prefix_attention_b1024_linked.h"
#include "dm05_prefix_attn_postnorm_residual_prenorm_b1024_linked.h"
#include "dm05_prefix_bf16_to_fp16_b1024_linked.h"
#include "dm05_prefix_embedding_b1024_linked.h"
#include "dm05_prefix_fp16_to_bf16_b1024_linked.h"
#include "dm05_prefix_image_merge_b1024_linked.h"
#include "dm05_prefix_input_rmsnorm_b1024_linked.h"
#include "dm05_prefix_post_ffn_norm_residual_b1024_linked.h"
#include "dm05_prefix_qkv_qknorm_rope_b1024_linked.h"
#include "dm05_suffix_attn_value_b1024_linked.h"
#include "dm05_suffix_qk_logits_b1024_linked.h"
#include "dm05_suffix_softmax_b1024_linked.h"
}

namespace dm05 {
namespace {

#define DM05_EXACT_ATTENTION_PARAMETERS                                                            \
    CUstream stream, CUdeviceptr query, CUdeviceptr key, CUdeviceptr value, CUdeviceptr lse,       \
        CUdeviceptr maximum, CUdeviceptr partial_count, CUdeviceptr partial_index,                 \
        CUdeviceptr full_count, CUdeviceptr full_index, CUdeviceptr query_offset,                  \
        CUdeviceptr token_type, CUdeviceptr image_group, CUdeviceptr key_valid, CUdeviceptr output

#if DM05_TARGET_SM == 89
CUresult LaunchExactAttention(int full_attention, DM05_EXACT_ATTENTION_PARAMETERS) {
    return dm05_launch_flex_b704_exact(full_attention, stream, query, key, value, lse, maximum,
                                       partial_count, partial_index, full_count, full_index,
                                       query_offset, token_type, image_group, key_valid, output,
                                       nullptr, 0);
}

CUresult LaunchExactSlidingAttention(DM05_EXACT_ATTENTION_PARAMETERS) {
    return LaunchExactAttention(0, stream, query, key, value, lse, maximum, partial_count,
                                partial_index, full_count, full_index, query_offset, token_type,
                                image_group, key_valid, output);
}

CUresult LaunchExactFullAttention(DM05_EXACT_ATTENTION_PARAMETERS) {
    return LaunchExactAttention(1, stream, query, key, value, lse, maximum, partial_count,
                                partial_index, full_count, full_index, query_offset, token_type,
                                image_group, key_valid, output);
}
#endif

#undef DM05_EXACT_ATTENTION_PARAMETERS

#define DM05_BUCKET_KERNELS(B)                                                                     \
    BucketKernels {                                                                                \
        B, dm05_prefix_embedding_b##B##_default, dm05_prefix_image_merge_b##B##_default,           \
            dm05_prefix_input_rmsnorm_b##B##_default, dm05_prefix_qkv_qknorm_rope_b##B##_default,  \
            dm05_prefix_attention_b##B##_default, nullptr, nullptr, nullptr,                       \
            dm05_prefix_attn_postnorm_residual_prenorm_b##B##_default,                             \
            dm05_prefix_bf16_to_fp16_b##B##_default, dm05_prefix_fp16_to_bf16_b##B##_default,      \
            dm05_prefix_post_ffn_norm_residual_b##B##_default,                                     \
            dm05_suffix_qk_logits_b##B##_default, dm05_suffix_softmax_b##B##_default,              \
            dm05_suffix_attn_value_b##B##_default                                                  \
    }

#define DM05_BUCKET_KERNELS_704                                                                    \
    BucketKernels {                                                                                \
        704, dm05_prefix_embedding_b704_default, dm05_prefix_image_merge_b704_default,             \
            dm05_prefix_input_rmsnorm_b704_default, dm05_prefix_qkv_qknorm_rope_b704_default,      \
            nullptr, LaunchExactSlidingAttention, LaunchExactFullAttention,                        \
            dm05_prefix_attention_head_to_token_b704_default,                                      \
            dm05_prefix_attn_postnorm_residual_prenorm_b704_default,                               \
            dm05_prefix_bf16_to_fp16_b704_default, dm05_prefix_fp16_to_bf16_b704_default,          \
            dm05_prefix_post_ffn_norm_residual_b704_default, dm05_suffix_qk_logits_b704_default,   \
            dm05_suffix_softmax_b704_default, dm05_suffix_attn_value_b704_default                  \
    }

const std::array<BucketKernels, 5> kBuckets = {DM05_BUCKET_KERNELS(576),
#if DM05_TARGET_SM == 89
                                               DM05_BUCKET_KERNELS_704,
#else
                                               DM05_BUCKET_KERNELS(704),
#endif
                                               DM05_BUCKET_KERNELS(768), DM05_BUCKET_KERNELS(896),
                                               DM05_BUCKET_KERNELS(1024)};

constexpr std::size_t kSuffixProfiles = 2;
const std::array<SuffixKernels, kSuffixProfiles> kSuffix = {{
    {10, dm05_action_input_bias_default, dm05_suffix_final_adarmsnorm_default,
     dm05_action_euler_bias_mask_default, dm05_suffix_input_adarmsnorm_default,
     dm05_suffix_qkv_qknorm_rope_default, dm05_suffix_attn_postnorm_residual_prenorm_default,
     dm05_suffix_geglu_gate_up_default, dm05_suffix_mlp_down_default,
     dm05_suffix_post_ffn_norm_residual_default, dm05_action_snapflow_update_default},
    {50, dm05_robotwin_action_input_bias_default, dm05_robotwin_suffix_final_adarmsnorm_default,
     dm05_robotwin_action_euler_bias_mask_default, dm05_robotwin_suffix_input_adarmsnorm_default,
     dm05_robotwin_suffix_qkv_qknorm_rope_default,
     dm05_robotwin_suffix_attn_postnorm_residual_prenorm_default,
     dm05_robotwin_suffix_geglu_gate_up_default, dm05_robotwin_suffix_mlp_down_default,
     dm05_robotwin_suffix_post_ffn_norm_residual_default,
     dm05_robotwin_action_snapflow_update_default},
}};

const std::array<BucketKernels, 2> kRobotwinBuckets = [] {
    std::array<BucketKernels, 2> result = {kBuckets[3], kBuckets[4]};
    result[0].suffix_qk_logits = dm05_robotwin_suffix_qk_logits_b896_default;
    result[0].suffix_softmax = dm05_robotwin_suffix_softmax_b896_default;
    result[0].suffix_attn_value = dm05_robotwin_suffix_attn_value_b896_default;
    result[1].suffix_qk_logits = dm05_robotwin_suffix_qk_logits_b1024_default;
    result[1].suffix_softmax = dm05_robotwin_suffix_softmax_b1024_default;
    result[1].suffix_attn_value = dm05_robotwin_suffix_attn_value_b1024_default;
    return result;
}();

struct KernelProfile {
    std::size_t suffix_length;
    const BucketKernels* buckets;
    std::size_t bucket_count;
    bool loads_extended_assets;
};
const std::array<KernelProfile, 2> kKernelProfiles = {{
    {kSuffix[0].sequence_length, kBuckets.data(), kBuckets.size(), false},
    {kSuffix[1].sequence_length, kRobotwinBuckets.data(), kRobotwinBuckets.size(), true},
}};
const KernelProfile* FindKernelProfile(std::size_t suffix_length) {
    for (const auto& profile : kKernelProfiles)
        if (profile.suffix_length == suffix_length)
            return &profile;
    return nullptr;
}

bool robotwin_loaded = false;
void LoadRobotwin() {
    load_dm05_robotwin_action_snapflow_update();
    load_dm05_robotwin_action_input_bias();
    load_dm05_robotwin_suffix_final_adarmsnorm();
    load_dm05_robotwin_action_euler_bias_mask();
    load_dm05_robotwin_suffix_input_adarmsnorm();
    load_dm05_robotwin_suffix_qkv_qknorm_rope();
    load_dm05_robotwin_suffix_attn_postnorm_residual_prenorm();
    load_dm05_robotwin_suffix_geglu_gate_up();
    load_dm05_robotwin_suffix_mlp_down();
    load_dm05_robotwin_suffix_post_ffn_norm_residual();
    load_dm05_robotwin_suffix_qk_logits_b896();
    load_dm05_robotwin_suffix_softmax_b896();
    load_dm05_robotwin_suffix_attn_value_b896();
    load_dm05_robotwin_suffix_qk_logits_b1024();
    load_dm05_robotwin_suffix_softmax_b1024();
    load_dm05_robotwin_suffix_attn_value_b1024();
    robotwin_loaded = true;
}
void UnloadRobotwin() {
    unload_dm05_robotwin_action_snapflow_update();
    unload_dm05_robotwin_suffix_attn_value_b1024();
    unload_dm05_robotwin_suffix_softmax_b1024();
    unload_dm05_robotwin_suffix_qk_logits_b1024();
    unload_dm05_robotwin_suffix_attn_value_b896();
    unload_dm05_robotwin_suffix_softmax_b896();
    unload_dm05_robotwin_suffix_qk_logits_b896();
    unload_dm05_robotwin_suffix_post_ffn_norm_residual();
    unload_dm05_robotwin_suffix_mlp_down();
    unload_dm05_robotwin_suffix_geglu_gate_up();
    unload_dm05_robotwin_suffix_attn_postnorm_residual_prenorm();
    unload_dm05_robotwin_suffix_qkv_qknorm_rope();
    unload_dm05_robotwin_suffix_input_adarmsnorm();
    unload_dm05_robotwin_action_euler_bias_mask();
    unload_dm05_robotwin_suffix_final_adarmsnorm();
    unload_dm05_robotwin_action_input_bias();
    robotwin_loaded = false;
}

#define DM05_LOAD_BUCKET(B)                                                                        \
    load_dm05_prefix_embedding_b##B();                                                             \
    load_dm05_prefix_image_merge_b##B();                                                           \
    load_dm05_prefix_input_rmsnorm_b##B();                                                         \
    load_dm05_prefix_qkv_qknorm_rope_b##B();                                                       \
    load_dm05_prefix_attention_b##B();                                                             \
    load_dm05_prefix_attn_postnorm_residual_prenorm_b##B();                                        \
    load_dm05_prefix_bf16_to_fp16_b##B();                                                          \
    load_dm05_prefix_fp16_to_bf16_b##B();                                                          \
    load_dm05_prefix_post_ffn_norm_residual_b##B();                                                \
    load_dm05_suffix_qk_logits_b##B();                                                             \
    load_dm05_suffix_softmax_b##B();                                                               \
    load_dm05_suffix_attn_value_b##B()

#define DM05_UNLOAD_BUCKET(B)                                                                      \
    unload_dm05_suffix_attn_value_b##B();                                                          \
    unload_dm05_suffix_softmax_b##B();                                                             \
    unload_dm05_suffix_qk_logits_b##B();                                                           \
    unload_dm05_prefix_post_ffn_norm_residual_b##B();                                              \
    unload_dm05_prefix_fp16_to_bf16_b##B();                                                        \
    unload_dm05_prefix_bf16_to_fp16_b##B();                                                        \
    unload_dm05_prefix_attn_postnorm_residual_prenorm_b##B();                                      \
    unload_dm05_prefix_attention_b##B();                                                           \
    unload_dm05_prefix_qkv_qknorm_rope_b##B();                                                     \
    unload_dm05_prefix_input_rmsnorm_b##B();                                                       \
    unload_dm05_prefix_image_merge_b##B();                                                         \
    unload_dm05_prefix_embedding_b##B()

std::mutex kernel_mutex;
std::size_t kernel_users = 0;
dexinf::cuda::ContextOwner kernel_context;
// Set when the owning context could not be entered for unloading. Some
// generated loaders cache handles, so no later owner may reuse the tables.
bool kernel_context_lost = false;

void RequireKernelContext(CUcontext* current) {
    std::string error;
    if (!kernel_context.CheckCurrent(current, &error)) {
        throw std::runtime_error("DM05 AOT kernels: " + error);
    }
}

void LoadExactFlexB704() {
#if DM05_TARGET_SM == 89
    char error[512] = {};
    CUresult result = dm05_load_flex_b704_exact(0, error, sizeof(error));
    if (result == CUDA_SUCCESS) {
        result = dm05_load_flex_b704_exact(1, error, sizeof(error));
    }
    if (result != CUDA_SUCCESS) {
        // Do not cache a half-loaded pair for a retry from another context.
        char unload_error[512] = {};
        static_cast<void>(dm05_unload_flex_b704_exact(unload_error, sizeof(unload_error)));
        throw std::runtime_error(error[0] == '\0' ? "failed to load exact b704 FlexAttention"
                                                  : error);
    }
#endif
}

void UnloadExactFlexB704() noexcept {
#if DM05_TARGET_SM == 89
    char error[512] = {};
    // Runtime destruction is noexcept.  The driver clears its cached handles
    // even if CUDA reports a teardown error, so never retain a stale CUfunction
    // and never terminate the process from a destructor path.
    static_cast<void>(dm05_unload_flex_b704_exact(error, sizeof(error)));
#endif
}

void LoadShared() {
    load_dm05_action_input_bias();
    load_dm05_time_bias_silu();
    load_dm05_modulation_bias();
    load_dm05_action_euler_bias_mask();
    load_dm05_action_snapflow_update();
    load_dm05_time_add();
    load_dm05_suffix_input_adarmsnorm();
    load_dm05_suffix_qkv_qknorm_rope();
    load_dm05_suffix_attn_postnorm_residual_prenorm();
    load_dm05_suffix_geglu_gate_up();
    load_dm05_suffix_mlp_down();
    load_dm05_suffix_post_ffn_norm_residual();
    load_dm05_suffix_final_adarmsnorm();
}

void UnloadShared() {
    unload_dm05_suffix_final_adarmsnorm();
    unload_dm05_suffix_post_ffn_norm_residual();
    unload_dm05_suffix_mlp_down();
    unload_dm05_suffix_geglu_gate_up();
    unload_dm05_suffix_attn_postnorm_residual_prenorm();
    unload_dm05_suffix_qkv_qknorm_rope();
    unload_dm05_suffix_input_adarmsnorm();
    unload_dm05_time_add();
    unload_dm05_action_snapflow_update();
    unload_dm05_action_euler_bias_mask();
    unload_dm05_modulation_bias();
    unload_dm05_time_bias_silu();
    unload_dm05_action_input_bias();
}

} // namespace

void AcquireDm05Kernels(std::size_t suffix_length) {
    const auto* profile = FindKernelProfile(suffix_length);
    if (profile == nullptr)
        throw std::invalid_argument("missing compiled suffix profile");
    std::lock_guard<std::mutex> lock(kernel_mutex);
    // Generated launchers use global handles; only their loading context may
    // share them. Check before loading or counting so a rejection is inert.
    if (kernel_context_lost) {
        throw std::runtime_error("DM05 AOT kernels belong to a CUDA context that can no longer be "
                                 "entered; restart the process");
    }
    CUcontext current = nullptr;
    RequireKernelContext(&current);
    if (kernel_users != 0) {
        if (profile->loads_extended_assets && !robotwin_loaded)
            LoadRobotwin();
        ++kernel_users;
        return;
    }
    // Load the only fallible C++ driver module before advancing the reference
    // count or loading the generated bundle.  A failed retry therefore cannot
    // leave kernel_users claiming a poisoned partially initialized state.
    LoadExactFlexB704();
    LoadShared();
    DM05_LOAD_BUCKET(576);
    DM05_LOAD_BUCKET(704);
    // Load eagerly so the owner context, not the first launch, binds it.
    load_dm05_prefix_attention_head_to_token_b704();
    DM05_LOAD_BUCKET(768);
    DM05_LOAD_BUCKET(896);
    DM05_LOAD_BUCKET(1024);
    if (profile->loads_extended_assets)
        LoadRobotwin();
    kernel_context.Own(current);
    kernel_users = 1;
}

void ReleaseDm05Kernels() {
    std::lock_guard<std::mutex> lock(kernel_mutex);
    if (kernel_users == 0) {
        throw std::logic_error("DM05 kernels released without an owner");
    }
    if (--kernel_users != 0) {
        return;
    }
    const dexinf::cuda::ScopedCurrentContext owner(kernel_context.Disown());
    if (!owner.active()) {
        // The owner cannot be entered (e.g. destroyed with its modules). Never
        // unload its handles under another context, and never let them be reused.
        kernel_context_lost = true;
        return;
    }
    if (robotwin_loaded)
        UnloadRobotwin();
    DM05_UNLOAD_BUCKET(1024);
    DM05_UNLOAD_BUCKET(896);
    DM05_UNLOAD_BUCKET(768);
    unload_dm05_prefix_attention_head_to_token_b704();
    DM05_UNLOAD_BUCKET(704);
    DM05_UNLOAD_BUCKET(576);
    UnloadShared();
    UnloadExactFlexB704();
}

void RequireDm05KernelContext() {
    std::lock_guard<std::mutex> lock(kernel_mutex);
    if (kernel_users == 0) {
        throw std::logic_error("DM05 kernels used without an owner");
    }
    RequireKernelContext(nullptr);
}

const SuffixKernels* FindSuffixKernels(std::size_t suffix_length) {
    for (const auto& value : kSuffix)
        if (value.sequence_length == suffix_length)
            return &value;
    return nullptr;
}

const BucketKernels* FindBucketKernels(std::size_t bucket, std::size_t suffix_length) {
    const auto* profile = FindKernelProfile(suffix_length);
    if (profile == nullptr)
        return nullptr;
    for (std::size_t index = 0; index < profile->bucket_count; ++index)
        if (profile->buckets[index].bucket == bucket)
            return &profile->buckets[index];
    return nullptr;
}

} // namespace dm05

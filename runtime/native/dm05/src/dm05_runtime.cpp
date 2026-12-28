#include "dm05_runtime.h"
#include "dm05_prefix_mlp_bf16.h"
#include "dm05_public_snapflow.h"
#include "dm05_public_qknorm.h"
#include "dm05_public_attention.h"
#include "dm05_public_transpose.h"
#include "dm05_public_prefix_postnorm.h"
#include "dm05_public_suffix_postnorm.h"

#include "dm05_cublaslt.h"
#include "dm05_debug_dump.h"
#include "dm05_device_weights.h"
#include "dm05_device_buffer.h"
#ifdef DM05_ENABLE_THOR_FP8
#include "dm05_thor_fp8.h"
#endif
#include "dm05_flex_block_metadata.h"
#include "dm05_kernels.h"
#include "dm05_snapflow_time_embedding_bf16.h"
#include "dm05_tensorrt.h"
#include "dm05_weight_pack.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <list>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <atomic>
#include <numbers>
#include <stdexcept>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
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
}

namespace dm05 {
namespace {

constexpr std::size_t kImageChannels = 3;
constexpr std::size_t kImageSize = 448;
constexpr std::size_t kImageTokens = 256;
constexpr std::int64_t kImageTokenId = 262144;
constexpr std::int64_t kPadTokenId = 0;
constexpr std::size_t kLayers = 34;
constexpr std::size_t kLanguageHidden = 2560;
constexpr std::size_t kLanguageIntermediate = 10240;
constexpr std::size_t kActionHidden = 1024;
constexpr std::size_t kQkvHidden = 4096;
constexpr std::size_t kAttentionHidden = 2048;
constexpr std::size_t kIntermediate = 4096;
constexpr std::size_t kHeadDimension = 256;
constexpr std::size_t kQueryHeads = 8;
constexpr std::size_t kKeyValueHeads = 4;
constexpr std::size_t kActionDimension = 32;
constexpr std::size_t kDiffusionSteps = 10;
constexpr std::size_t kModulation = 3 * kActionHidden;

bool PublicGraphLogging() {
    const char* value = std::getenv("DM05_GRAPH_CACHE_LOG");
    return value != nullptr && std::string_view(value) == "1";
}

[[noreturn]] void ThrowCuda(cudaError_t status, std::string_view operation) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        ThrowCuda(status, operation);
    }
}

void CheckDriver(CUresult status, std::string_view operation) {
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* name = nullptr;
    const char* message = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name == nullptr ? "CUDA_ERROR_UNKNOWN" : name) + " (" +
                             (message == nullptr ? "no driver error text" : message) + ")");
}

class CudaEvent {
  public:
    CudaEvent() = default;
    ~CudaEvent() {
        if (event_ != nullptr) {
            static_cast<void>(cudaEventDestroy(event_));
        }
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void Create() {
        if (event_ != nullptr) {
            throw std::logic_error("CUDA timing event is already initialized");
        }
        CheckCuda(cudaEventCreate(&event_), "cudaEventCreate");
    }

    cudaEvent_t get() const {
        return event_;
    }

  private:
    cudaEvent_t event_ = nullptr;
};

std::uint16_t FloatToBfloat16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

float Bfloat16ToFloat(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

std::vector<std::uint16_t> BuildRope(const std::vector<std::int64_t>& positions, float theta,
                                     float factor, bool cosine) {
    std::vector<std::uint16_t> output(positions.size() * kHeadDimension);
    for (std::size_t token = 0; token < positions.size(); ++token) {
        for (std::size_t dimension = 0; dimension < kHeadDimension / 2; ++dimension) {
            const float exponent =
                static_cast<float>(2U * dimension) / static_cast<float>(kHeadDimension);
            const float inverse_frequency = 1.0F / std::pow(theta, exponent);
            const float angle = static_cast<float>(positions[token]) * inverse_frequency / factor;
            const float value = cosine ? std::cos(angle) : std::sin(angle);
            const std::uint16_t bf16 = FloatToBfloat16(value);
            const std::size_t offset = token * kHeadDimension + dimension;
            output[offset] = bf16;
            output[offset + kHeadDimension / 2] = bf16;
        }
    }
    return output;
}

std::vector<std::uint16_t> GatherRope(const std::vector<std::uint16_t>& table,
                                      const std::vector<std::int64_t>& positions) {
    const std::size_t table_rows = table.size() / kHeadDimension;
    std::vector<std::uint16_t> output(positions.size() * kHeadDimension);
    for (std::size_t token = 0; token < positions.size(); ++token) {
        const std::int64_t position = positions[token];
        if (position < 0 || static_cast<std::size_t>(position) >= table_rows) {
            throw std::invalid_argument("RoPE position exceeds the startup table");
        }
        const auto* source = table.data() + static_cast<std::size_t>(position) * kHeadDimension;
        std::memcpy(output.data() + token * kHeadDimension, source,
                    kHeadDimension * sizeof(std::uint16_t));
    }
    return output;
}

std::pair<std::vector<std::uint16_t>, std::vector<std::uint16_t>>
BuildPublicRope(std::size_t rows, float theta, float factor, cudaStream_t stream) {
    const auto inverse = PublicRopeInverseFrequency(theta, factor);
    const std::size_t elements = rows * kHeadDimension;
    std::vector<std::uint16_t> cosine(elements), sine(elements);
    DeviceBuffer frequency(sizeof(inverse));
    DeviceBuffer cosine_gpu(elements * sizeof(std::uint16_t));
    DeviceBuffer sine_gpu(elements * sizeof(std::uint16_t));
    CheckCuda(cudaMemcpyAsync(frequency.get(), inverse.data(), sizeof(inverse),
                              cudaMemcpyHostToDevice, stream),
              "upload public RoPE inverse frequencies");
    CheckCuda(PublicRopeTable(frequency.get(), cosine_gpu.get(), sine_gpu.get(), rows, stream),
              "build public CUDA RoPE tables");
    CheckCuda(cudaMemcpyAsync(cosine.data(), cosine_gpu.get(), cosine_gpu.bytes(),
                              cudaMemcpyDeviceToHost, stream),
              "download public RoPE cosine table");
    CheckCuda(cudaMemcpyAsync(sine.data(), sine_gpu.get(), sine_gpu.bytes(), cudaMemcpyDeviceToHost,
                              stream),
              "download public RoPE sine table");
    CheckCuda(cudaStreamSynchronize(stream), "finish public RoPE startup tables");
    return {std::move(cosine), std::move(sine)};
}

double ElapsedMilliseconds(const CudaEvent& start, const CudaEvent& finish,
                           std::string_view label) {
    float elapsed = 0.0F;
    CheckCuda(cudaEventElapsedTime(&elapsed, start.get(), finish.get()), label);
    return static_cast<double>(elapsed);
}

std::vector<std::uint16_t> BuildTimeEmbedding() {
    std::vector<std::uint16_t> output(kDiffusionSteps * kActionHidden);
    for (std::size_t step = 0; step < kDiffusionSteps; ++step) {
        const float time =
            Bfloat16ToFloat(FloatToBfloat16(1.0F - static_cast<float>(step) / kDiffusionSteps));
        for (std::size_t index = 0; index < kActionHidden / 2; ++index) {
            const float fraction =
                static_cast<float>(index) / static_cast<float>(kActionHidden / 2 - 1);
            const float period = 0.004F * std::pow(1000.0F, fraction);
            const float angle = time * (2.0F * std::numbers::pi_v<float>) / period;
            output[step * kActionHidden + index] = FloatToBfloat16(std::sin(angle));
            output[step * kActionHidden + index + kActionHidden / 2] =
                FloatToBfloat16(std::cos(angle));
        }
    }
    return output;
}

std::vector<std::uint16_t> BuildSnapflowTimeEmbedding() {
    auto output = BuildTimeEmbedding();
    static_assert(generated::kSnapflowTimeEmbeddingBf16.size() == kActionHidden);
    // Only replace the active SnapFlow1 t=1 row. The remaining legacy 10-step
    // rows retain their existing host-generated values.
    std::copy(generated::kSnapflowTimeEmbeddingBf16.begin(),
              generated::kSnapflowTimeEmbeddingBf16.end(), output.begin());
    return output;
}

std::vector<std::uint16_t> BuildTargetTimeEmbedding() {
    std::vector<std::uint16_t> output(kDiffusionSteps * kActionHidden);
    for (std::size_t step = 0; step < kDiffusionSteps; ++step) {
        for (std::size_t index = 0; index < kActionHidden / 2; ++index) {
            output[step * kActionHidden + index] = FloatToBfloat16(0.0F);
            output[step * kActionHidden + index + kActionHidden / 2] = FloatToBfloat16(1.0F);
        }
    }
    return output;
}

template <typename T>
void Upload(const std::vector<T>& source, DeviceBuffer& destination, cudaStream_t stream,
            std::string_view label) {
    const std::size_t bytes = source.size() * sizeof(T);
    if (bytes > destination.bytes()) {
        throw std::runtime_error(std::string(label) + " exceeds device buffer");
    }
    CheckCuda(
        cudaMemcpyAsync(destination.get(), source.data(), bytes, cudaMemcpyHostToDevice, stream),
        label);
}

CUdeviceptr Bf16Offset(const DeviceBuffer& buffer, std::size_t elements) {
    return buffer.driver() + elements * sizeof(std::uint16_t);
}

DeviceTensorView RequireWeight(const DeviceWeightPack& pack, const std::string& name) {
    const auto* tensor = pack.Find(name);
    if (tensor == nullptr) {
        throw std::runtime_error("missing device weight: " + name);
    }
    return *tensor;
}

std::string RequireString(const char* value, std::string_view label) {
    if (value == nullptr || value[0] == '\0') {
        throw std::invalid_argument(std::string(label) + " must not be empty");
    }
    return value;
}

struct CapturedGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    std::size_t cuda_graph_nodes = 0;
    std::size_t suffix_iterations_per_replay = 0;

    ~CapturedGraph() {
        if (graph_exec != nullptr)
            static_cast<void>(cudaGraphExecDestroy(graph_exec));
        if (graph != nullptr)
            static_cast<void>(cudaGraphDestroy(graph));
    }
    CapturedGraph() = default;
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
};

struct GraphProfile {
    explicit GraphProfile(std::size_t value) : bucket(value) {}
    ~GraphProfile() = default;

    GraphProfile(const GraphProfile&) = delete;
    GraphProfile& operator=(const GraphProfile&) = delete;

    std::size_t bucket;
    std::size_t actual_prefix_len = 0;
    std::vector<std::size_t> prefix_mlp_context_ids;
    const BucketKernels* kernels = nullptr;
#ifdef DM05_ENABLE_THOR_FP8
    std::unique_ptr<ThorFp8Profile> thor;
#endif
    DeviceBuffer attention_mask_i64;
    std::unique_ptr<Bf16GemmPlan> prefix_qkv_plan;
    std::unique_ptr<Bf16GemmPlan> prefix_output_plan;
    std::unique_ptr<Bf16GemmPlan> prefix_mlp_gate_up_plan;
    std::unique_ptr<Bf16GemmPlan> prefix_mlp_down_plan;

    DeviceBuffer input_ids;
    DeviceBuffer key_valid;
    DeviceBuffer token_type;
    DeviceBuffer image_groups;
    DeviceBuffer token_type_native;
    DeviceBuffer image_groups_native;
    DeviceBuffer prefix_attention_lse;
    DeviceBuffer prefix_attention_max;
    DeviceBuffer prefix_attention_query_offset;
    DeviceBuffer prefix_attention_block_metadata;
    DeviceBuffer prefix_attention_native_block_metadata;
    DeviceBuffer prefix_visible;
    DeviceBuffer image_features_fp16;
    DeviceBuffer image_features_bf16;
    DeviceBuffer hidden_a;
    DeviceBuffer hidden_b;
    DeviceBuffer normalized;
    DeviceBuffer prefix_qkv;
    DeviceBuffer prefix_query;
    DeviceBuffer prefix_keys;
    DeviceBuffer prefix_values;
    DeviceBuffer prefix_attention_flex;
    DeviceBuffer prefix_attention;
    DeviceBuffer public_prefix_attention_bias;
    DeviceBuffer public_prefix_attention_accumulation;
    DeviceBuffer attention_projection;
    DeviceBuffer prefix_residual;
    DeviceBuffer prefix_mlp_input;
    DeviceBuffer prefix_mlp_gate;
    DeviceBuffer prefix_mlp_up;
    DeviceBuffer prefix_mlp_hidden;
    DeviceBuffer prefix_mlp_input_fp16;
    DeviceBuffer prefix_mlp_output_fp16;
    DeviceBuffer prefix_mlp_output_bf16;
    DeviceBuffer prefix_cos_sliding;
    DeviceBuffer prefix_sin_sliding;
    DeviceBuffer prefix_cos_full;
    DeviceBuffer prefix_sin_full;
    DeviceBuffer suffix_cos_sliding;
    DeviceBuffer suffix_sin_sliding;
    DeviceBuffer suffix_cos_full;
    DeviceBuffer suffix_sin_full;
    DeviceBuffer action_mask;
    DeviceBuffer action_a;
    DeviceBuffer action_b;
    DeviceBuffer linear_update;
    DeviceBuffer public_action_input_fp32;
    DeviceBuffer public_suffix_input_fp32;
    DeviceBuffer public_suffix_final_fp32;
    DeviceBuffer public_velocity_fp32;
    DeviceBuffer public_action_fp32;
    DeviceBuffer suffix_a;
    DeviceBuffer suffix_b;
    DeviceBuffer suffix_prenorm;
    DeviceBuffer suffix_qkv;
    DeviceBuffer suffix_query;
    DeviceBuffer suffix_key;
    DeviceBuffer suffix_value;
    DeviceBuffer suffix_logits;
    DeviceBuffer suffix_probabilities;
    DeviceBuffer suffix_attention;
    DeviceBuffer suffix_residual;
    DeviceBuffer suffix_mlp_input;
    DeviceBuffer suffix_mlp_hidden;
    DeviceBuffer suffix_mlp_output;
    DeviceBuffer suffix_final_hidden;
    DeviceBuffer debug_prefix_layer0_input;
    DeviceBuffer debug_prefix_layer0_prenorm;
    DeviceBuffer debug_prefix_layer0_qkv;
    DeviceBuffer debug_prefix_layer0_query;
    DeviceBuffer debug_prefix_layer0_key;
    DeviceBuffer debug_prefix_layer0_value;
    DeviceBuffer debug_prefix_layer0_attention;
    DeviceBuffer debug_prefix_layer0_attention_projection;
    DeviceBuffer debug_prefix_layer0_post_attention_residual;
    DeviceBuffer debug_prefix_layer0_mlp_input;
    DeviceBuffer debug_prefix_layer0_mlp_output;
    DeviceBuffer debug_prefix_layer0_hidden_output;
    DeviceBuffer debug_suffix_stages;
    DeviceBuffer debug_suffix_final_hidden;
    DeviceBuffer debug_linear_update;
    DeviceBuffer debug_action;
    DeviceBuffer debug_layer0_prenorm;
    DeviceBuffer debug_layer0_qkv;
    DeviceBuffer debug_layer0_query;
    DeviceBuffer debug_layer0_key;
    DeviceBuffer debug_layer0_value;
    DeviceBuffer debug_layer0_logits;
    DeviceBuffer debug_layer0_probabilities;
    DeviceBuffer debug_layer0_attention;
    DeviceBuffer debug_layer0_attention_projection;
    DeviceBuffer debug_layer0_post_attention_residual;
    DeviceBuffer debug_layer0_mlp_input;
    DeviceBuffer debug_layer0_mlp_hidden;
    DeviceBuffer debug_layer0_mlp_output;

    std::unique_ptr<CapturedGraph> captured_graph;
};

struct PublicGraphVariant {
    GraphProfile* profile;
    std::size_t prefix_len;
    std::unique_ptr<CapturedGraph> graph;
};

std::atomic_flag active_runtime = ATOMIC_FLAG_INIT;
class SingleRuntimeLease {
  public:
    SingleRuntimeLease() {
        if (active_runtime.test_and_set()) {
            throw std::invalid_argument("dexinf supports one native model instance per process");
        }
    }
    ~SingleRuntimeLease() {
        active_runtime.clear();
    }
};

class RuntimeImpl {
  public:
    explicit RuntimeImpl(const Dm05RuntimeConfig& config)
        : device_(config.cuda_device), diffusion_steps_(config.diffusion_steps),
          image_count_(config.image_count), suffix_length_(config.chunk_size),
          image_input_elements_(image_count_ * kImageChannels * kImageSize * kImageSize),
          action_elements_(suffix_length_ * kActionDimension),
          suffix_hidden_elements_(suffix_length_ * kActionHidden),
          snapflow_(config.sampling_mode == DM05_SAMPLING_SNAPFLOW1 ||
                    config.sampling_mode == DM05_SAMPLING_PUBLIC_SNAPFLOW1_FP32),
          public_fp32_(config.sampling_mode == DM05_SAMPLING_PUBLIC_SNAPFLOW1_FP32),
          prefix_bf16_(config.prefix_mlp_backend == DM05_PREFIX_MLP_BF16),
          snapflow_velocity_clip_(config.snapflow_velocity_clip),
          weight_path_(RequireString(config.weight_pack_path, "weight_pack_path")),
          vision_engine_path_(RequireString(config.vision_engine_path, "vision_engine_path")),
          debug_dump_directory_(debug_dump::ConfiguredDirectory()) {
        if (config.abi_version != DM05_RUNTIME_ABI_VERSION) {
            throw std::invalid_argument("DM05 runtime ABI version mismatch");
        }
        if (image_count_ == 0 || suffix_length_ == 0) {
            throw std::invalid_argument("image_count and chunk_size must be positive");
        }
        suffix_kernels_ = FindSuffixKernels(suffix_length_);
        if (suffix_kernels_ == nullptr) {
            throw std::invalid_argument("missing compiled suffix profile");
        }
        thor_fp8_ = config.thor_fp8 != 0;
        if (config.thor_fp8 > 1)
            throw std::invalid_argument("thorFP8 must be boolean");
#ifndef DM05_ENABLE_THOR_FP8
        if (thor_fp8_)
            throw std::invalid_argument("thorFP8 requires an SM110 native build");
#endif
        if (thor_fp8_)
            thor_weight_path_ =
                RequireString(config.thor_fp8_weight_pack_path, "thor_fp8_weight_pack_path");
        if (config.sampling_mode != DM05_SAMPLING_LEGACY_EULER &&
            config.sampling_mode != DM05_SAMPLING_SNAPFLOW1 &&
            config.sampling_mode != DM05_SAMPLING_PUBLIC_SNAPFLOW1_FP32) {
            throw std::invalid_argument("unsupported DM05 sampling_mode");
        }
        if ((!snapflow_ && diffusion_steps_ != 10) || (snapflow_ && diffusion_steps_ != 1)) {
            throw std::invalid_argument(
                "legacy_euler requires 10 steps and snapflow1 requires 1 step");
        }
        if (!std::isfinite(snapflow_velocity_clip_) || snapflow_velocity_clip_ <= 0.0F ||
            (snapflow_ && snapflow_velocity_clip_ != 20.0F)) {
            throw std::invalid_argument("strict SnapFlow v2 requires velocity_clip=20");
        }
        if (config.prefix_buckets == nullptr || config.prefix_bucket_count == 0) {
            throw std::invalid_argument("prefix_buckets must not be empty");
        }
        if (config.prefix_mlp_backend != DM05_PREFIX_MLP_FP8_TENSORRT && !prefix_bf16_) {
            throw std::invalid_argument("unsupported prefix_mlp_backend");
        }
        if (prefix_bf16_) {
            if (config.prefix_mlp_engine_count != 0) {
                throw std::invalid_argument("BF16 Prefix requires no FP8 engines");
            }
        } else {
            if (thor_fp8_)
                throw std::invalid_argument(
                    "thorFP8 requires a BF16 base weight pack, not Prefix TRT engines");
            if (config.prefix_mlp_engine_paths == nullptr ||
                config.prefix_mlp_engine_count != kLayers) {
                throw std::invalid_argument(
                    "prefix_mlp_engine_paths must contain exactly 34 engines");
            }
            prefix_engine_paths_.reserve(kLayers);
            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                prefix_engine_paths_.push_back(
                    RequireString(config.prefix_mlp_engine_paths[layer], "prefix_mlp_engine_path"));
            }
        }
        buckets_.assign(config.prefix_buckets, config.prefix_buckets + config.prefix_bucket_count);
        if (!std::is_sorted(buckets_.begin(), buckets_.end()) ||
            std::adjacent_find(buckets_.begin(), buckets_.end()) != buckets_.end()) {
            throw std::invalid_argument("prefix_buckets must be strictly increasing and unique");
        }
        for (const std::size_t bucket : buckets_) {
            if (FindBucketKernels(bucket, suffix_length_) == nullptr) {
                throw std::invalid_argument("unsupported Prefix bucket " + std::to_string(bucket));
            }
        }
        try {
            Initialize();
        } catch (...) {
            Cleanup();
            throw;
        }
    }

    ~RuntimeImpl() {
        Cleanup();
    }

    void Cleanup() noexcept {
        // Teardown may be triggered by the embedding application's caller thread.
        static_cast<void>(cudaSetDevice(device_));
        if (stream_ != nullptr) {
            static_cast<void>(cudaStreamSynchronize(stream_));
        }
        public_graphs_.clear();
        profiles_.clear();
        for (auto& workspace : public_suffix_attention_workspace_)
            workspace.reset();
        public_prefix_output_weights_.clear();
        public_suffix_output_weights_.clear();
        for (auto& role : public_prefix_mlp_weights_)
            role.clear();
        for (auto& role : public_suffix_mlp_weights_)
            role.clear();
#ifdef DM05_ENABLE_THOR_FP8
        thor_weights_.reset();
#endif
        mlp_engines_.clear();
        vision_engine_.reset();
        public_qkv_.reset();
        weights_.reset();
        host_weights_.reset();
        cublas_.reset();
        if (kernels_acquired_) {
            ReleaseDm05Kernels();
            kernels_acquired_ = false;
        }
        if (stream_ != nullptr) {
            static_cast<void>(cudaStreamDestroy(stream_));
            stream_ = nullptr;
        }
    }

    RuntimeImpl(const RuntimeImpl&) = delete;
    RuntimeImpl& operator=(const RuntimeImpl&) = delete;

    void Infer(const Dm05InferRequest& request, Dm05InferResponse* response);
    const std::string& device_name() const {
        return device_name_;
    }
    const std::string& device_uuid() const {
        return device_uuid_;
    }

  private:
    void Initialize();
    bool thor_fp8_ = false;
    std::string thor_weight_path_;
#ifdef DM05_ENABLE_THOR_FP8
    std::unique_ptr<ThorFp8Weights> thor_weights_;
#endif
    void InitializeEngines();
    void BuildModulations();
    std::unique_ptr<GraphProfile> MakeProfile(std::size_t bucket);
    void AllocateProfileBuffers(GraphProfile& profile);
    void ConfigureMlpProfile(GraphProfile& profile);
    void PrepareDummy(GraphProfile& profile);
    std::unique_ptr<CapturedGraph> Capture(GraphProfile& profile);
    CapturedGraph& PublicGraph(GraphProfile& profile, std::size_t prefix_len);
    double UploadRequest(GraphProfile& profile, const Dm05InferRequest& request);
    void MaybeDumpDebugOutputs(const GraphProfile& profile);
    std::size_t RunModel(GraphProfile& profile);
    void RunPrefix(GraphProfile& profile);
    std::size_t RunSuffix(GraphProfile& profile);
    GraphProfile& SelectProfile(std::size_t request_length);

    SingleRuntimeLease instance_lease_;
    int device_;
    std::string device_name_;
    std::string device_uuid_;
    std::size_t diffusion_steps_;
    std::size_t image_count_;
    std::size_t suffix_length_;
    std::size_t image_input_elements_;
    std::size_t action_elements_;
    std::size_t suffix_hidden_elements_;
    const SuffixKernels* suffix_kernels_ = nullptr;
    bool snapflow_;
    bool public_fp32_;
    bool prefix_bf16_;
    float snapflow_velocity_clip_;
    std::string weight_path_;
    std::string vision_engine_path_;
    std::vector<std::string> prefix_engine_paths_;
    std::vector<std::size_t> buckets_;
    std::mutex inference_mutex_;
    std::uint64_t policy_calls_ = 0;
    std::uint64_t cumulative_suffix_iterations_ = 0;
    cudaStream_t stream_ = nullptr;
    bool kernels_acquired_ = false;
    bool debug_dump_completed_ = false;
    std::optional<std::filesystem::path> debug_dump_directory_;

    std::unique_ptr<WeightPack> host_weights_;
    std::unique_ptr<DeviceWeightPack> weights_;
    std::unique_ptr<CublasLtContext> cublas_;
    std::unique_ptr<PublicQkvGemm> public_qkv_;
    // Compact K, V, aligned bias, accumulation. One stable maximum allocation
    // shared by all layers/profiles; Infer owns the single stream exclusively.
    std::array<std::unique_ptr<DeviceBuffer>, 4> public_suffix_attention_workspace_;
    std::vector<std::unique_ptr<DeviceBuffer>> public_prefix_output_weights_;
    // Original [1024,2048] suffix O weights: 34 * 4 MiB, both public backends.
    std::vector<std::unique_ptr<DeviceBuffer>> public_suffix_output_weights_;
    // Original gate/up/down layouts, public BF16 only: 34*3*50 MiB = 5100 MiB.
    // Keep separate allocations so the validated packed slab/views stay intact.
    std::array<std::vector<std::unique_ptr<DeviceBuffer>>, 3> public_prefix_mlp_weights_;
    // Original suffix gate/up/down layouts, both public backends: 816 MiB.
    std::array<std::vector<std::unique_ptr<DeviceBuffer>>, 3> public_suffix_mlp_weights_;
    std::unique_ptr<Bf16GemmPlan> suffix_action_input_plan_;
    std::unique_ptr<Bf16GemmPlan> suffix_action_input_bias_plan_;
    std::unique_ptr<Bf16GemmPlan> suffix_qkv_plan_;
    std::unique_ptr<Bf16GemmPlan> suffix_output_plan_;
    std::unique_ptr<Bf16GemmPlan> suffix_action_output_plan_;
    std::unique_ptr<Bf16GemmPlan> suffix_action_output_bias_plan_;
    std::unique_ptr<Fp32GemmPlan> public_action_input_plan_;
    std::unique_ptr<Fp32GemmPlan> public_action_output_plan_;
    DeviceBuffer public_action_input_weight_;
    DeviceBuffer public_action_input_bias_;
    DeviceBuffer public_action_output_weight_;
    DeviceBuffer public_action_output_bias_;
    std::unique_ptr<TensorRtEngine> vision_engine_;
    std::vector<std::unique_ptr<TensorRtEngine>> mlp_engines_;
    DeviceBuffer trt_memory_;
    DeviceBuffer vision_input_fp16_;
    DeviceBuffer input_modulations_;
    DeviceBuffer mlp_modulations_;
    DeviceBuffer final_modulations_;
    DeviceBuffer snapflow_zero_bias_;
    std::vector<std::uint16_t> rope_sliding_cos_;
    std::vector<std::uint16_t> rope_sliding_sin_;
    std::vector<std::uint16_t> rope_full_cos_;
    std::vector<std::uint16_t> rope_full_sin_;
    CudaEvent input_upload_start_;
    CudaEvent vision_start_;
    CudaEvent vision_end_;
    CudaEvent graph_end_;
    CudaEvent output_copy_end_;
    std::vector<std::unique_ptr<GraphProfile>> profiles_;
    // All variants share their bucket buffers and fixed TRT context bindings.
    // Infer synchronizes each request under inference_mutex_ before reuse.
    std::list<PublicGraphVariant> public_graphs_;
    static constexpr std::size_t kPublicGraphCacheLimit = 64;
};

void RuntimeImpl::Initialize() {
    if (debug_dump_directory_.has_value()) {
        debug_dump::RequireExistingDirectory(*debug_dump_directory_);
    }
    if (device_ < 0) {
        throw std::invalid_argument("cuda_device must be non-negative");
    }
    CheckCuda(cudaSetDevice(device_), "cudaSetDevice");
    CheckCuda(cudaFree(nullptr), "initialize CUDA context");
    cudaDeviceProp device_properties{};
    CheckCuda(cudaGetDeviceProperties(&device_properties, device_), "cudaGetDeviceProperties");
    if (device_properties.major * 10 + device_properties.minor != DM05_TARGET_SM) {
        throw std::invalid_argument(
            "native AOT architecture does not match the GPU; rebuild for this target");
    }
    device_name_ = device_properties.name;
    const auto* uuid = reinterpret_cast<const unsigned char*>(device_properties.uuid.bytes);
    std::array<char, 41> uuid_text{};
    std::snprintf(uuid_text.data(), uuid_text.size(),
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                  "%02x%02x%02x%02x%02x%02x",
                  uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6], uuid[7], uuid[8],
                  uuid[9], uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]);
    device_uuid_ = uuid_text.data();
    CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
              "cudaStreamCreateWithFlags");
    if (public_fp32_) {
        CheckCuda(ConfigurePublicPrefixAttention(), "configure public attention");
        const auto maximum_bucket = buckets_.back();
        const std::array<std::size_t, 4> workspace_bytes{
            {PublicSuffixAttentionKeyValueBytes(maximum_bucket, suffix_length_),
             PublicSuffixAttentionKeyValueBytes(maximum_bucket, suffix_length_),
             PublicSuffixAttentionBiasBytes(maximum_bucket, suffix_length_),
             PublicSuffixAttentionAccumulationBytes(maximum_bucket, suffix_length_)}};
        for (std::size_t i = 0; i < workspace_bytes.size(); ++i) {
            if (workspace_bytes[i] == 0)
                throw std::invalid_argument("unsupported public attention shape");
            public_suffix_attention_workspace_[i] = std::make_unique<DeviceBuffer>();
            public_suffix_attention_workspace_[i]->Allocate(workspace_bytes[i]);
        }
    }
    input_upload_start_.Create();
    vision_start_.Create();
    vision_end_.Create();
    graph_end_.Create();
    output_copy_end_.Create();
    AcquireDm05Kernels(suffix_length_);
    kernels_acquired_ = true;

    std::vector<std::int64_t> rope_positions(buckets_.back() + suffix_length_);
    for (std::size_t position = 0; position < rope_positions.size(); ++position) {
        rope_positions[position] = static_cast<std::int64_t>(position);
    }
    if (public_fp32_) {
        auto sliding = BuildPublicRope(rope_positions.size(), 10000.0F, 1.0F, stream_);
        auto full = BuildPublicRope(rope_positions.size(), 1'000'000.0F, 8.0F, stream_);
        rope_sliding_cos_ = std::move(sliding.first);
        rope_sliding_sin_ = std::move(sliding.second);
        rope_full_cos_ = std::move(full.first);
        rope_full_sin_ = std::move(full.second);
    } else {
        rope_sliding_cos_ = BuildRope(rope_positions, 10000.0F, 1.0F, true);
        rope_sliding_sin_ = BuildRope(rope_positions, 10000.0F, 1.0F, false);
        rope_full_cos_ = BuildRope(rope_positions, 1'000'000.0F, 8.0F, true);
        rope_full_sin_ = BuildRope(rope_positions, 1'000'000.0F, 8.0F, false);
    }

    std::string error;
    host_weights_ = WeightPack::Open(weight_path_, &error);
    if (host_weights_ == nullptr) {
        throw std::runtime_error(error);
    }
    weights_ = DeviceWeightPack::Upload(*host_weights_, stream_, &error);
    cublas_ = CublasLtContext::Create(64ULL << 20U, &error);
    if (weights_ == nullptr || cublas_ == nullptr) {
        throw std::runtime_error(error);
    }
    if (public_fp32_) {
        public_qkv_ = PublicQkvGemm::Create(stream_, &error);
        if (public_qkv_ == nullptr)
            throw std::runtime_error(error);
        public_prefix_output_weights_.reserve(kLayers);
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto& packed = RequireWeight(
                *weights_, "language.layers." + std::to_string(layer) + ".attn.o.weight");
            if (packed.dtype != PackedDtype::kBf16 || packed.shape.size() != 2 ||
                packed.shape[0] != kAttentionHidden || packed.shape[1] != kLanguageHidden ||
                packed.bytes != kAttentionHidden * kLanguageHidden * sizeof(std::uint16_t)) {
                throw std::invalid_argument(
                    "public Prefix O weight has an invalid BF16 packed shape");
            }
            auto original = std::make_unique<DeviceBuffer>(packed.bytes);
            CheckCuda(TransposePublicOutputWeight(stream_,
                                                  static_cast<const std::uint16_t*>(packed.data),
                                                  static_cast<std::uint16_t*>(original->get())),
                      "restore original public Prefix O layout");
            public_prefix_output_weights_.push_back(std::move(original));
        }
        public_suffix_output_weights_.reserve(kLayers);
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto& packed = RequireWeight(*weights_, "action.layers." + std::to_string(layer) +
                                                              ".attn.o.weight");
            if (packed.dtype != PackedDtype::kBf16 || packed.shape.size() != 2 ||
                packed.shape[0] != kAttentionHidden || packed.shape[1] != kActionHidden ||
                packed.bytes != kAttentionHidden * kActionHidden * sizeof(std::uint16_t)) {
                throw std::invalid_argument(
                    "public suffix O weight has an invalid BF16 packed shape");
            }
            auto original = std::make_unique<DeviceBuffer>(packed.bytes);
            CheckCuda(TransposePublicLinearWeight(stream_,
                                                  static_cast<const std::uint16_t*>(packed.data),
                                                  static_cast<std::uint16_t*>(original->get()),
                                                  kAttentionHidden, kActionHidden),
                      "restore original public suffix O layout");
            public_suffix_output_weights_.push_back(std::move(original));
        }
        constexpr std::array<const char*, 3> suffix_mlp_roles = {"gate", "up", "down"};
        for (std::size_t role = 0; role < suffix_mlp_roles.size(); ++role) {
            const std::size_t input_features = role == 2 ? kIntermediate : kActionHidden;
            const std::size_t output_features = role == 2 ? kActionHidden : kIntermediate;
            public_suffix_mlp_weights_[role].reserve(kLayers);
            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                const auto& packed =
                    RequireWeight(*weights_, "action.layers." + std::to_string(layer) + ".mlp." +
                                                 suffix_mlp_roles[role] + ".weight");
                if (packed.dtype != PackedDtype::kBf16 || packed.shape.size() != 2 ||
                    packed.shape[0] != input_features || packed.shape[1] != output_features ||
                    packed.bytes != input_features * output_features * sizeof(std::uint16_t)) {
                    throw std::invalid_argument(
                        "public suffix MLP weight has an invalid BF16 packed shape");
                }
                auto original = std::make_unique<DeviceBuffer>(packed.bytes);
                CheckCuda(TransposePublicLinearWeight(
                              stream_, static_cast<const std::uint16_t*>(packed.data),
                              static_cast<std::uint16_t*>(original->get()), input_features,
                              output_features),
                          "restore original public suffix MLP layout");
                public_suffix_mlp_weights_[role].push_back(std::move(original));
            }
        }
        if (prefix_bf16_) {
            constexpr std::array<const char*, 3> roles = {"gate", "up", "down"};
            for (std::size_t role = 0; role < roles.size(); ++role) {
                const std::size_t input_features =
                    role == 2 ? kLanguageIntermediate : kLanguageHidden;
                const std::size_t output_features =
                    role == 2 ? kLanguageHidden : kLanguageIntermediate;
                public_prefix_mlp_weights_[role].reserve(kLayers);
                for (std::size_t layer = 0; layer < kLayers; ++layer) {
                    const auto& packed =
                        RequireWeight(*weights_, "language.layers." + std::to_string(layer) +
                                                     ".mlp." + roles[role] + ".weight");
                    if (packed.dtype != PackedDtype::kBf16 || packed.shape.size() != 2 ||
                        packed.shape[0] != input_features || packed.shape[1] != output_features ||
                        packed.bytes != input_features * output_features * sizeof(std::uint16_t)) {
                        throw std::invalid_argument(
                            "public Prefix MLP weight has an invalid BF16 packed shape");
                    }
                    auto original = std::make_unique<DeviceBuffer>(packed.bytes);
                    CheckCuda(TransposePublicLinearWeight(
                                  stream_, static_cast<const std::uint16_t*>(packed.data),
                                  static_cast<std::uint16_t*>(original->get()), input_features,
                                  output_features),
                              "restore original public Prefix MLP layout");
                    public_prefix_mlp_weights_[role].push_back(std::move(original));
                }
            }
        }
    }
    if (!public_fp32_) {
        suffix_qkv_plan_ =
            Bf16GemmPlan::Create(*cublas_, suffix_length_, kQkvHidden, kActionHidden, &error);
    }
#ifdef DM05_ENABLE_THOR_FP8
    if (thor_fp8_) {
        thor_weights_ =
            std::make_unique<ThorFp8Weights>(thor_weight_path_.c_str(), suffix_length_, stream_);
        rope_sliding_cos_ = thor_weights_->Rope("sliding", "cos");
        rope_sliding_sin_ = thor_weights_->Rope("sliding", "sin");
        rope_full_cos_ = thor_weights_->Rope("full", "cos");
        rope_full_sin_ = thor_weights_->Rope("full", "sin");
    }
#endif
    if (snapflow_) {
        if (!public_fp32_) {
            suffix_output_plan_ = Bf16GemmPlan::Create(*cublas_, suffix_length_, kActionHidden,
                                                       kAttentionHidden, &error, false);
        }
        const auto& action_input_bias = RequireWeight(*weights_, "action.input.bias");
        const auto& action_output_bias = RequireWeight(*weights_, "action.output.bias");
        if (public_fp32_) {
            auto convert_weight = [&](const char* name, DeviceBuffer& destination, bool transpose) {
                const auto& weight = RequireWeight(*weights_, name);
                destination.Allocate(weight.bytes * 2U);
                CheckCuda(transpose
                              ? PublicProjectionWeightFp32(weight.data, destination.get(),
                                                           weight.shape[0], weight.shape[1],
                                                           stream_)
                              : PublicBf16ToFp32(weight.data, destination.get(),
                                                 weight.bytes / sizeof(std::uint16_t), stream_),
                          "materialize verified public FP32 projection parameter");
            };
            convert_weight("action.input.weight", public_action_input_weight_, true);
            convert_weight("action.input.bias", public_action_input_bias_, false);
            convert_weight("action.output.weight", public_action_output_weight_, true);
            convert_weight("action.output.bias", public_action_output_bias_, false);
            public_action_input_plan_ =
                Fp32GemmPlan::Create(*cublas_, suffix_length_, kActionHidden, kActionDimension,
                                     public_action_input_bias_.get(), &error);
            public_action_output_plan_ =
                Fp32GemmPlan::Create(*cublas_, suffix_length_, kActionDimension, kActionHidden,
                                     public_action_output_bias_.get(), &error);
        } else {
            suffix_action_input_bias_plan_ =
                Bf16GemmPlan::CreateWithBias(*cublas_, suffix_length_, kActionHidden,
                                             kActionDimension, action_input_bias.data, &error);
            suffix_action_output_bias_plan_ =
                Bf16GemmPlan::CreateWithBias(*cublas_, suffix_length_, kActionDimension,
                                             kActionHidden, action_output_bias.data, &error);
        }
        snapflow_zero_bias_.Allocate(kActionHidden * sizeof(std::uint16_t));
        CheckCuda(
            cudaMemsetAsync(snapflow_zero_bias_.get(), 0, snapflow_zero_bias_.bytes(), stream_),
            "initialize SnapFlow zero bias");
    } else {
        suffix_output_plan_ =
            Bf16GemmPlan::Create(*cublas_, suffix_length_, kActionHidden, kAttentionHidden, &error);
        suffix_action_input_plan_ =
            Bf16GemmPlan::Create(*cublas_, suffix_length_, kActionHidden, kActionDimension, &error);
        suffix_action_output_plan_ = Bf16GemmPlan::Create(
            *cublas_, suffix_length_, kActionDimension, kActionHidden, &error, false);
    }
    if ((!public_fp32_ && (suffix_qkv_plan_ == nullptr || suffix_output_plan_ == nullptr)) ||
        (public_fp32_ &&
         (public_action_input_plan_ == nullptr || public_action_output_plan_ == nullptr)) ||
        (snapflow_ && !public_fp32_ &&
         (suffix_action_input_bias_plan_ == nullptr ||
          suffix_action_output_bias_plan_ == nullptr)) ||
        (!snapflow_ &&
         (suffix_action_input_plan_ == nullptr || suffix_action_output_plan_ == nullptr))) {
        throw std::runtime_error(error);
    }

    InitializeEngines();
    BuildModulations();
    for (const std::size_t bucket : buckets_) {
        auto profile = MakeProfile(bucket);
        if (!public_fp32_)
            PrepareDummy(*profile);
        ConfigureMlpProfile(*profile);
        if (!public_fp32_)
            profile->captured_graph = Capture(*profile);
        profiles_.push_back(std::move(profile));
    }
    CheckCuda(cudaStreamSynchronize(stream_), "complete runtime initialization");
}

void RuntimeImpl::InitializeEngines() {
    std::string error;
    vision_engine_ = TensorRtEngine::Open(vision_engine_path_, &error);
    if (vision_engine_ == nullptr) {
        throw std::runtime_error(error);
    }
    const auto* vision_input = static_cast<const TensorRtTensor*>(nullptr);
    const auto* vision_output = static_cast<const TensorRtTensor*>(nullptr);
    for (const auto& tensor : vision_engine_->tensors()) {
        if (tensor.mode == nvinfer1::TensorIOMode::kINPUT) {
            vision_input = &tensor;
        } else if (tensor.mode == nvinfer1::TensorIOMode::kOUTPUT) {
            vision_output = &tensor;
        }
    }
    const std::vector<std::int64_t> input_shape = {static_cast<std::int64_t>(image_count_), 3, 448,
                                                   448};
    if (vision_engine_->tensors().size() != 2 || vision_input == nullptr ||
        vision_output == nullptr || vision_input->name != "pixel_values" ||
        vision_output->name != "image_features" ||
        vision_input->dtype != nvinfer1::DataType::kHALF ||
        vision_output->dtype != nvinfer1::DataType::kHALF ||
        !vision_engine_->SetInputShape(vision_input->name, input_shape, &error) ||
        vision_engine_->TensorShape(vision_output->name) !=
            std::vector<std::int64_t>({static_cast<std::int64_t>(image_count_), 256, 2560})) {
        throw std::runtime_error("unsupported DM05 vision TensorRT contract: " + error);
    }

    std::size_t trt_bytes = vision_engine_->device_memory_bytes();
    mlp_engines_.reserve(prefix_engine_paths_.size());
    for (std::size_t layer = 0; layer < prefix_engine_paths_.size(); ++layer) {
        auto engine = TensorRtEngine::Open(prefix_engine_paths_[layer], &error);
        if (engine == nullptr) {
            throw std::runtime_error(error);
        }
        const TensorRtTensor* mlp_input = nullptr;
        const TensorRtTensor* mlp_output = nullptr;
        for (const auto& tensor : engine->tensors()) {
            if (tensor.name == "hidden_states" && tensor.mode == nvinfer1::TensorIOMode::kINPUT) {
                mlp_input = &tensor;
            } else if (tensor.name == "layer_out" &&
                       tensor.mode == nvinfer1::TensorIOMode::kOUTPUT) {
                mlp_output = &tensor;
            }
        }
        if (engine->tensors().size() != 2 || mlp_input == nullptr || mlp_output == nullptr ||
            mlp_input->dtype != nvinfer1::DataType::kHALF ||
            mlp_output->dtype != nvinfer1::DataType::kHALF) {
            throw std::runtime_error("unsupported Prefix MLP TensorRT I/O contract at layer " +
                                     std::to_string(layer));
        }
        trt_bytes = std::max(trt_bytes, engine->device_memory_bytes());
        mlp_engines_.push_back(std::move(engine));
    }
    trt_memory_.Allocate(std::max<std::size_t>(trt_bytes, 1));
    if (!vision_engine_->SetDeviceMemory(trt_memory_.get(), trt_memory_.bytes(), &error)) {
        throw std::runtime_error(error);
    }
    for (auto& engine : mlp_engines_) {
        if (!engine->SetDeviceMemory(trt_memory_.get(), trt_memory_.bytes(), &error)) {
            throw std::runtime_error(error);
        }
    }
    vision_input_fp16_.Allocate(image_input_elements_ * sizeof(std::uint16_t));
}

void RuntimeImpl::BuildModulations() {
    constexpr std::size_t layer_elements = kLayers * kDiffusionSteps * kModulation;
    input_modulations_.Allocate(layer_elements * sizeof(std::uint16_t));
    mlp_modulations_.Allocate(layer_elements * sizeof(std::uint16_t));
    final_modulations_.Allocate(kDiffusionSteps * kModulation * sizeof(std::uint16_t));

    DeviceBuffer time_embedding(kDiffusionSteps * kActionHidden * 2U);
    DeviceBuffer time_scratch(kDiffusionSteps * kActionHidden * 2U);
    DeviceBuffer cond_a(kDiffusionSteps * kActionHidden * 2U);
    DeviceBuffer cond_b(kDiffusionSteps * kActionHidden * 2U);
    DeviceBuffer modulation_scratch(kDiffusionSteps * kModulation * 2U);
    Upload(snapflow_ ? BuildSnapflowTimeEmbedding() : BuildTimeEmbedding(), time_embedding, stream_,
           "upload time embedding");

    std::string error;
    const CUstream driver_stream = reinterpret_cast<CUstream>(stream_);
    const auto& time_in_weight = RequireWeight(*weights_, "time.mlp_in.weight");
    const auto& time_in_bias = RequireWeight(*weights_, "time.mlp_in.bias");
    const auto& time_out_weight = RequireWeight(*weights_, "time.mlp_out.weight");
    const auto& time_out_bias = RequireWeight(*weights_, "time.mlp_out.bias");
    constexpr std::size_t layer_bytes = kDiffusionSteps * kModulation * sizeof(std::uint16_t);

    auto dump_debug_bf16 = [&](std::string_view filename, const DeviceBuffer& source,
                               std::size_t elements) {
        if (!debug_dump_directory_.has_value()) {
            return;
        }
        const auto target = *debug_dump_directory_ / filename;
        const std::array<std::filesystem::path, 1> targets = {target};
        debug_dump::RequireTargetsAbsent(targets);
        std::vector<std::uint16_t> host(elements);
        CheckCuda(cudaMemcpyAsync(host.data(), source.get(), host.size() * sizeof(host[0]),
                                  cudaMemcpyDeviceToHost, stream_),
                  "download modulation debug stage");
        CheckCuda(cudaStreamSynchronize(stream_), "synchronize modulation debug stage");
        debug_dump::WriteExclusive(target, host.data(), host.size() * sizeof(host[0]));
    };

    if (!snapflow_) {
        auto time_plan = Bf16GemmPlan::Create(*cublas_, kDiffusionSteps, kActionHidden,
                                              kActionHidden, &error, false);
        auto modulation_plan = Bf16GemmPlan::Create(*cublas_, kDiffusionSteps, kModulation,
                                                    kActionHidden, &error, false);
        if (time_plan == nullptr || modulation_plan == nullptr) {
            throw std::runtime_error(error);
        }
        if (!time_plan->Run(*cublas_, time_embedding.get(), time_in_weight.data, time_scratch.get(),
                            stream_, &error)) {
            throw std::runtime_error(error);
        }
        CheckDriver(dm05_time_bias_silu_default(driver_stream, time_scratch.driver(),
                                                reinterpret_cast<CUdeviceptr>(time_in_bias.data),
                                                cond_a.driver()),
                    "time input bias/SiLU");
        if (!time_plan->Run(*cublas_, cond_a.get(), time_out_weight.data, time_scratch.get(),
                            stream_, &error)) {
            throw std::runtime_error(error);
        }
        CheckDriver(dm05_time_bias_silu_default(driver_stream, time_scratch.driver(),
                                                reinterpret_cast<CUdeviceptr>(time_out_bias.data),
                                                cond_b.driver()),
                    "time output bias/SiLU");

        auto build = [&](const std::string& name, CUdeviceptr output) {
            const auto& weight = RequireWeight(*weights_, name + ".weight");
            const auto& bias = RequireWeight(*weights_, name + ".bias");
            if (!modulation_plan->Run(*cublas_, cond_b.get(), weight.data, modulation_scratch.get(),
                                      stream_, &error)) {
                throw std::runtime_error(error);
            }
            CheckDriver(dm05_modulation_bias_default(driver_stream, modulation_scratch.driver(),
                                                     reinterpret_cast<CUdeviceptr>(bias.data),
                                                     output),
                        "AdaRMS modulation bias");
        };
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            build("action.modulation.input." + std::to_string(layer),
                  input_modulations_.driver() + layer * layer_bytes);
            build("action.modulation.mlp." + std::to_string(layer),
                  mlp_modulations_.driver() + layer * layer_bytes);
        }
        build("action.modulation.final", final_modulations_.driver());
        CheckCuda(cudaStreamSynchronize(stream_), "build time modulations");
        return;
    }

    auto run_fused_bias = [&](const DeviceTensorView& weight, const DeviceTensorView& bias,
                              const void* input, void* output, std::int64_t output_columns,
                              std::int64_t reduction_columns) {
        auto plan = Bf16GemmPlan::CreateWithBias(*cublas_, diffusion_steps_, output_columns,
                                                 reduction_columns, bias.data, &error);
        if (plan == nullptr || !plan->Run(*cublas_, input, weight.data, output, stream_, &error)) {
            throw std::runtime_error(error);
        }
    };
    run_fused_bias(time_in_weight, time_in_bias, time_embedding.get(), time_scratch.get(),
                   kActionHidden, kActionHidden);
    dump_debug_bf16("time_embedding.bf16", time_embedding, diffusion_steps_ * kActionHidden);
    dump_debug_bf16("time_in_linear.bf16", time_scratch, diffusion_steps_ * kActionHidden);
    CheckDriver(dm05_time_bias_silu_default(driver_stream, time_scratch.driver(),
                                            snapflow_zero_bias_.driver(), cond_a.driver()),
                "time input SiLU");
    dump_debug_bf16("time_in_silu.bf16", cond_a, diffusion_steps_ * kActionHidden);
    run_fused_bias(time_out_weight, time_out_bias, cond_a.get(), time_scratch.get(), kActionHidden,
                   kActionHidden);
    dump_debug_bf16("time_out_linear.bf16", time_scratch, diffusion_steps_ * kActionHidden);
    CheckDriver(dm05_time_bias_silu_default(driver_stream, time_scratch.driver(),
                                            snapflow_zero_bias_.driver(), cond_b.driver()),
                "time output SiLU");
    dump_debug_bf16("time_out_silu.bf16", cond_b, diffusion_steps_ * kActionHidden);

    DeviceBuffer target_embedding(kDiffusionSteps * kActionHidden * 2U);
    DeviceBuffer target_cond(kDiffusionSteps * kActionHidden * 2U);
    Upload(BuildTargetTimeEmbedding(), target_embedding, stream_, "upload target-time embedding");
    const auto& target_in_weight = RequireWeight(*weights_, "target_time.mlp_in.weight");
    const auto& target_in_bias = RequireWeight(*weights_, "target_time.mlp_in.bias");
    const auto& target_out_weight = RequireWeight(*weights_, "target_time.mlp_out.weight");
    const auto& target_out_bias = RequireWeight(*weights_, "target_time.mlp_out.bias");
    run_fused_bias(target_in_weight, target_in_bias, target_embedding.get(), time_scratch.get(),
                   kActionHidden, kActionHidden);
    dump_debug_bf16("target_time_embedding.bf16", target_embedding,
                    diffusion_steps_ * kActionHidden);
    dump_debug_bf16("target_time_in_linear.bf16", time_scratch, diffusion_steps_ * kActionHidden);
    CheckDriver(dm05_time_bias_silu_default(driver_stream, time_scratch.driver(),
                                            snapflow_zero_bias_.driver(), target_cond.driver()),
                "target-time input SiLU");
    dump_debug_bf16("target_time_in_silu.bf16", target_cond, diffusion_steps_ * kActionHidden);
    run_fused_bias(target_out_weight, target_out_bias, target_cond.get(), time_scratch.get(),
                   kActionHidden, kActionHidden);
    dump_debug_bf16("target_time_out_linear.bf16", time_scratch, diffusion_steps_ * kActionHidden);
    CheckDriver(dm05_time_add_default(driver_stream, cond_b.driver(), time_scratch.driver(),
                                      cond_a.driver()),
                "add current/target-time conditioning");
    dump_debug_bf16("adarms_cond.bf16", cond_a, diffusion_steps_ * kActionHidden);

    auto build = [&](const std::string& name, CUdeviceptr output) {
        const auto& weight = RequireWeight(*weights_, name + ".weight");
        const auto& bias = RequireWeight(*weights_, name + ".bias");
        run_fused_bias(weight, bias, cond_a.get(), reinterpret_cast<void*>(output), kModulation,
                       kActionHidden);
    };
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        build("action.modulation.input." + std::to_string(layer),
              input_modulations_.driver() + layer * layer_bytes);
        build("action.modulation.mlp." + std::to_string(layer),
              mlp_modulations_.driver() + layer * layer_bytes);
    }
    build("action.modulation.final", final_modulations_.driver());
    CheckCuda(cudaStreamSynchronize(stream_), "build time modulations");
}

std::unique_ptr<GraphProfile> RuntimeImpl::MakeProfile(std::size_t bucket) {
    auto profile = std::make_unique<GraphProfile>(bucket);
    profile->kernels = FindBucketKernels(bucket, suffix_length_);
    if (profile->kernels == nullptr) {
        throw std::invalid_argument("unsupported Prefix bucket " + std::to_string(bucket));
    }
    const bool has_native_attention = profile->kernels->attention_native != nullptr;
    const bool has_exact_attention = profile->kernels->attention_sliding != nullptr &&
                                     profile->kernels->attention_full != nullptr &&
                                     profile->kernels->attention_head_to_token != nullptr;
    if (has_native_attention == has_exact_attention) {
        throw std::logic_error("Prefix bucket must provide exactly one complete attention backend");
    }
    std::string error;
    if (!public_fp32_) {
        profile->prefix_qkv_plan =
            Bf16GemmPlan::Create(*cublas_, bucket, kQkvHidden, kLanguageHidden, &error);
    }
    if (!public_fp32_) {
        profile->prefix_output_plan =
            Bf16GemmPlan::Create(*cublas_, bucket, kLanguageHidden, kAttentionHidden, &error);
    }
    if (!public_fp32_ &&
        (profile->prefix_qkv_plan == nullptr || profile->prefix_output_plan == nullptr)) {
        throw std::runtime_error(error);
    }
    if (prefix_bf16_ && !public_fp32_) {
        profile->prefix_mlp_gate_up_plan =
            Bf16GemmPlan::Create(*cublas_, bucket, kLanguageIntermediate, kLanguageHidden, &error);
        profile->prefix_mlp_down_plan =
            Bf16GemmPlan::Create(*cublas_, bucket, kLanguageHidden, kLanguageIntermediate, &error);
        if (!profile->prefix_mlp_gate_up_plan || !profile->prefix_mlp_down_plan) {
            throw std::runtime_error(error);
        }
    }
    AllocateProfileBuffers(*profile);
#ifdef DM05_ENABLE_THOR_FP8
    if (thor_fp8_)
        profile->thor = std::make_unique<ThorFp8Profile>(bucket, suffix_length_, image_count_,
                                                         *thor_weights_, *cublas_, stream_);
#endif
    return profile;
}

void RuntimeImpl::AllocateProfileBuffers(GraphProfile& p) {
    if (thor_fp8_)
        p.attention_mask_i64.Allocate(p.bucket * sizeof(std::int64_t));
    const std::size_t prefix_elements = p.bucket * kLanguageHidden;
    const std::size_t cache_elements = kKeyValueHeads * p.bucket * kHeadDimension;
    const std::size_t total_kv = p.bucket + suffix_length_;
    p.input_ids.Allocate(p.bucket * sizeof(std::int64_t));
    p.key_valid.Allocate(p.bucket * sizeof(std::int8_t));
    p.token_type.Allocate(p.bucket * sizeof(std::int64_t));
    p.image_groups.Allocate(p.bucket * sizeof(std::int64_t));
    p.token_type_native.Allocate(p.bucket * sizeof(std::int8_t));
    p.image_groups_native.Allocate(p.bucket * sizeof(std::int32_t));
    p.prefix_attention_lse.Allocate(kQueryHeads * p.bucket * sizeof(float));
    p.prefix_attention_max.Allocate(kQueryHeads * p.bucket * sizeof(float));
    p.prefix_attention_query_offset.Allocate(sizeof(std::int64_t));
    p.prefix_attention_block_metadata.Allocate(flex_attention::MetadataLayout(p.bucket).elements *
                                               sizeof(std::int32_t));
    p.prefix_attention_native_block_metadata.Allocate(
        flex_attention::NativeMetadataLayout(p.bucket).elements * sizeof(std::int32_t));
    p.prefix_visible.Allocate(p.bucket * sizeof(std::int8_t));
    p.image_features_fp16.Allocate(prefix_elements * 2U);
    p.image_features_bf16.Allocate(prefix_elements * 2U);
    p.hidden_a.Allocate(prefix_elements * 2U);
    p.hidden_b.Allocate(prefix_elements * 2U);
    p.normalized.Allocate(prefix_elements * 2U);
    p.prefix_qkv.Allocate(p.bucket * kQkvHidden * 2U);
    p.prefix_query.Allocate(kQueryHeads * p.bucket * kHeadDimension * 2U);
    p.prefix_keys.Allocate(kLayers * cache_elements * 2U);
    p.prefix_values.Allocate(kLayers * cache_elements * 2U);
    p.prefix_attention_flex.Allocate(p.bucket * kAttentionHidden * 2U);
    p.prefix_attention.Allocate(p.bucket * kAttentionHidden * 2U);
    if (public_fp32_) {
        p.public_prefix_attention_bias.Allocate(p.bucket * p.bucket * sizeof(std::uint16_t));
        p.public_prefix_attention_accumulation.Allocate(
            PublicPrefixAttentionAccumulationBytes(p.bucket));
    }
    p.attention_projection.Allocate(prefix_elements * 2U);
    p.prefix_residual.Allocate(prefix_elements * 2U);
    p.prefix_mlp_input.Allocate(prefix_elements * 2U);
    if (prefix_bf16_) {
        p.prefix_mlp_gate.Allocate(p.bucket * kLanguageIntermediate * 2U);
        p.prefix_mlp_up.Allocate(p.bucket * kLanguageIntermediate * 2U);
        p.prefix_mlp_hidden.Allocate(p.bucket * kLanguageIntermediate * 2U);
    }
    p.prefix_mlp_input_fp16.Allocate(prefix_elements * 2U);
    p.prefix_mlp_output_fp16.Allocate(prefix_elements * 2U);
    p.prefix_mlp_output_bf16.Allocate(prefix_elements * 2U);
    p.prefix_cos_sliding.Allocate(p.bucket * kHeadDimension * 2U);
    p.prefix_sin_sliding.Allocate(p.bucket * kHeadDimension * 2U);
    p.prefix_cos_full.Allocate(p.bucket * kHeadDimension * 2U);
    p.prefix_sin_full.Allocate(p.bucket * kHeadDimension * 2U);
    p.suffix_cos_sliding.Allocate(suffix_length_ * kHeadDimension * 2U);
    p.suffix_sin_sliding.Allocate(suffix_length_ * kHeadDimension * 2U);
    p.suffix_cos_full.Allocate(suffix_length_ * kHeadDimension * 2U);
    p.suffix_sin_full.Allocate(suffix_length_ * kHeadDimension * 2U);
    p.action_mask.Allocate(kActionDimension * 2U);
    p.action_a.Allocate(action_elements_ * 2U);
    p.action_b.Allocate(action_elements_ * 2U);
    p.linear_update.Allocate(action_elements_ * 2U);
    if (public_fp32_) {
        p.public_action_input_fp32.Allocate(action_elements_ * sizeof(float));
        p.public_suffix_input_fp32.Allocate(suffix_hidden_elements_ * sizeof(float));
        p.public_suffix_final_fp32.Allocate(suffix_hidden_elements_ * sizeof(float));
        p.public_velocity_fp32.Allocate(action_elements_ * sizeof(float));
        p.public_action_fp32.Allocate(action_elements_ * sizeof(float));
    }
    p.suffix_a.Allocate(suffix_hidden_elements_ * 2U);
    p.suffix_b.Allocate(suffix_hidden_elements_ * 2U);
    p.suffix_prenorm.Allocate(suffix_hidden_elements_ * 2U);
    p.suffix_qkv.Allocate(suffix_length_ * kQkvHidden * 2U);
    p.suffix_query.Allocate(kQueryHeads * suffix_length_ * kHeadDimension * 2U);
    p.suffix_key.Allocate(kKeyValueHeads * suffix_length_ * kHeadDimension * 2U);
    p.suffix_value.Allocate(kKeyValueHeads * suffix_length_ * kHeadDimension * 2U);
    p.suffix_logits.Allocate(kQueryHeads * suffix_length_ * total_kv * sizeof(float));
    p.suffix_probabilities.Allocate(kQueryHeads * suffix_length_ * total_kv * 2U);
    p.suffix_attention.Allocate(suffix_length_ * kAttentionHidden * 2U);
    p.suffix_residual.Allocate(suffix_hidden_elements_ * 2U);
    p.suffix_mlp_input.Allocate(suffix_hidden_elements_ * 2U);
    p.suffix_mlp_hidden.Allocate(suffix_length_ * kIntermediate * 2U);
    p.suffix_mlp_output.Allocate(suffix_hidden_elements_ * 2U);
    p.suffix_final_hidden.Allocate(suffix_hidden_elements_ * 2U);
    if (debug_dump_directory_.has_value()) {
        p.debug_prefix_layer0_input.Allocate(prefix_elements * 2U);
        p.debug_prefix_layer0_prenorm.Allocate(prefix_elements * 2U);
        p.debug_prefix_layer0_qkv.Allocate(p.bucket * kQkvHidden * 2U);
        p.debug_prefix_layer0_query.Allocate(kQueryHeads * p.bucket * kHeadDimension * 2U);
        p.debug_prefix_layer0_key.Allocate(cache_elements * 2U);
        p.debug_prefix_layer0_value.Allocate(cache_elements * 2U);
        p.debug_prefix_layer0_attention.Allocate(p.bucket * kAttentionHidden * 2U);
        p.debug_prefix_layer0_attention_projection.Allocate(prefix_elements * 2U);
        p.debug_prefix_layer0_post_attention_residual.Allocate(prefix_elements * 2U);
        p.debug_prefix_layer0_mlp_input.Allocate(prefix_elements * 2U);
        p.debug_prefix_layer0_mlp_output.Allocate(prefix_elements * 2U);
        p.debug_prefix_layer0_hidden_output.Allocate(prefix_elements * 2U);
        p.debug_suffix_stages.Allocate((kLayers + 1U) * suffix_hidden_elements_ * 2U);
        p.debug_suffix_final_hidden.Allocate(suffix_hidden_elements_ * 2U);
        const std::size_t action_bytes =
            action_elements_ * (public_fp32_ ? sizeof(float) : sizeof(std::uint16_t));
        p.debug_linear_update.Allocate(action_bytes);
        p.debug_action.Allocate(action_bytes);
        p.debug_layer0_prenorm.Allocate(suffix_hidden_elements_ * 2U);
        p.debug_layer0_qkv.Allocate(suffix_length_ * kQkvHidden * 2U);
        p.debug_layer0_query.Allocate(kQueryHeads * suffix_length_ * kHeadDimension * 2U);
        p.debug_layer0_key.Allocate(kKeyValueHeads * suffix_length_ * kHeadDimension * 2U);
        p.debug_layer0_value.Allocate(kKeyValueHeads * suffix_length_ * kHeadDimension * 2U);
        p.debug_layer0_logits.Allocate(kQueryHeads * suffix_length_ * total_kv * sizeof(float));
        p.debug_layer0_probabilities.Allocate(kQueryHeads * suffix_length_ * total_kv * 2U);
        p.debug_layer0_attention.Allocate(suffix_length_ * kAttentionHidden * 2U);
        p.debug_layer0_attention_projection.Allocate(suffix_hidden_elements_ * 2U);
        p.debug_layer0_post_attention_residual.Allocate(suffix_hidden_elements_ * 2U);
        p.debug_layer0_mlp_input.Allocate(suffix_hidden_elements_ * 2U);
        p.debug_layer0_mlp_hidden.Allocate(suffix_length_ * kIntermediate * 2U);
        p.debug_layer0_mlp_output.Allocate(suffix_hidden_elements_ * 2U);
    }
    CheckCuda(
        cudaMemsetAsync(p.image_features_fp16.get(), 0, p.image_features_fp16.bytes(), stream_),
        "zero image feature workspace");
}

void RuntimeImpl::ConfigureMlpProfile(GraphProfile& profile) {
    if (prefix_bf16_)
        return;
    const std::vector<std::int64_t> shape = {1, static_cast<std::int64_t>(profile.bucket),
                                             static_cast<std::int64_t>(kLanguageHidden)};
    std::string error;
    for (auto& engine : mlp_engines_) {
        if (!engine->CreateProfileContext(&error) ||
            !engine->SetInputShape("hidden_states", shape, &error) ||
            engine->TensorShape("hidden_states") != shape ||
            engine->TensorShape("layer_out") != shape ||
            !engine->SetTensorAddress("hidden_states", profile.prefix_mlp_input_fp16.get(),
                                      &error) ||
            !engine->SetTensorAddress("layer_out", profile.prefix_mlp_output_fp16.get(), &error)) {
            throw std::runtime_error(error);
        }
        profile.prefix_mlp_context_ids.push_back(engine->CurrentContextId());
    }
}

void RuntimeImpl::PrepareDummy(GraphProfile& profile) {
    std::vector<std::int64_t> ids;
    std::vector<std::int64_t> mask;
    std::vector<std::int64_t> types;
    ids.push_back(2);
    mask.push_back(1);
    types.push_back(0);
    for (std::size_t image = 0; image < image_count_; ++image) {
        for (std::size_t token = 0; token < kImageTokens; ++token) {
            ids.push_back(kImageTokenId);
            mask.push_back(1);
            types.push_back(1);
        }
        if (image + 1 < image_count_) {
            ids.push_back(2);
            mask.push_back(1);
            types.push_back(0);
        }
    }
    std::vector<std::uint16_t> images(image_input_elements_, 0U);
    std::vector<float> noise(action_elements_, 0.0F);
    std::array<float, kActionDimension> action_mask{};
    action_mask.fill(1.0F);
    const Dm05InferRequest request = {
        .images = images.data(),
        .images_len = images.size(),
        .input_ids = ids.data(),
        .prefix_len = ids.size(),
        .attention_mask = mask.data(),
        .token_type_ids = types.data(),
        .diffusion_noise = noise.data(),
        .diffusion_noise_len = noise.size(),
        .action_mask = action_mask.data(),
        .action_mask_len = action_mask.size(),
    };
    UploadRequest(profile, request);
    CheckCuda(cudaStreamSynchronize(stream_), "prepare dummy graph input");
}

std::unique_ptr<CapturedGraph> RuntimeImpl::Capture(GraphProfile& profile) {
    auto captured = std::make_unique<CapturedGraph>();
    for (int warmup = 0; warmup < 2; ++warmup) {
        static_cast<void>(RunModel(profile));
    }
    CheckCuda(cudaStreamSynchronize(stream_), "warm static DM05 profile");
    CheckCuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal),
              "cudaStreamBeginCapture");
    try {
        captured->suffix_iterations_per_replay = RunModel(profile);
        if (captured->suffix_iterations_per_replay != diffusion_steps_) {
            throw std::logic_error("captured suffix iteration count mismatch");
        }
        CheckCuda(cudaStreamEndCapture(stream_, &captured->graph), "cudaStreamEndCapture");
        CheckCuda(cudaGraphGetNodes(captured->graph, nullptr, &captured->cuda_graph_nodes),
                  "cudaGraphGetNodes");
        if (captured->cuda_graph_nodes == 0) {
            throw std::logic_error("captured CUDA graph contains no nodes");
        }
    } catch (...) {
        cudaGraph_t abandoned = nullptr;
        static_cast<void>(cudaStreamEndCapture(stream_, &abandoned));
        if (abandoned != nullptr) {
            static_cast<void>(cudaGraphDestroy(abandoned));
        }
        throw;
    }
    CheckCuda(cudaGraphInstantiate(&captured->graph_exec, captured->graph, 0),
              "cudaGraphInstantiate");
    CheckCuda(cudaGraphLaunch(captured->graph_exec, stream_), "cudaGraphLaunch");
    CheckCuda(cudaStreamSynchronize(stream_), "validate captured DM05 profile");
    return captured;
}

CapturedGraph& RuntimeImpl::PublicGraph(GraphProfile& profile, std::size_t prefix_len) {
    profile.actual_prefix_len = prefix_len;
    const auto found = std::find_if(
        public_graphs_.begin(), public_graphs_.end(), [&](const PublicGraphVariant& entry) {
            return entry.profile == &profile && entry.prefix_len == prefix_len;
        });
    const bool log = PublicGraphLogging();
    if (found != public_graphs_.end()) {
        public_graphs_.splice(public_graphs_.begin(), public_graphs_, found);
        if (log)
            std::fprintf(stderr, "DM05 public graph cache hit bucket=%zu length=%zu entries=%zu\n",
                         profile.bucket, prefix_len, public_graphs_.size());
        return *public_graphs_.front().graph;
    }
    // The preceding request completed under the same lock and stream. No graph
    // can still be in flight here. Evict before creating the next executable.
    if (public_graphs_.size() == kPublicGraphCacheLimit) {
        if (log)
            std::fprintf(stderr, "DM05 public graph cache evict bucket=%zu length=%zu\n",
                         public_graphs_.back().profile->bucket, public_graphs_.back().prefix_len);
        public_graphs_.pop_back();
    }
    auto captured = Capture(profile);
    public_graphs_.push_front(PublicGraphVariant{&profile, prefix_len, std::move(captured)});
    if (log)
        std::fprintf(stderr, "DM05 public graph cache miss bucket=%zu length=%zu entries=%zu\n",
                     profile.bucket, prefix_len, public_graphs_.size());
    return *public_graphs_.front().graph;
}

double RuntimeImpl::UploadRequest(GraphProfile& p, const Dm05InferRequest& request) {
    const auto prepare_start = std::chrono::steady_clock::now();
    if (request.images == nullptr || request.input_ids == nullptr ||
        request.attention_mask == nullptr || request.token_type_ids == nullptr ||
        request.diffusion_noise == nullptr || request.action_mask == nullptr) {
        throw std::invalid_argument("inference request contains a null tensor");
    }
    if (request.images_len != image_input_elements_ ||
        request.diffusion_noise_len != action_elements_ ||
        request.action_mask_len != kActionDimension) {
        throw std::invalid_argument("inference request has an invalid tensor length");
    }
    if (request.prefix_len == 0 || request.prefix_len > p.bucket) {
        throw std::invalid_argument("Prefix length does not fit selected bucket");
    }

    std::vector<std::int64_t> ids(p.bucket, kPadTokenId);
    std::vector<std::int64_t> attention(p.bucket, 0);
    std::vector<std::int8_t> key_valid(p.bucket, 0);
    std::vector<std::int8_t> token_types(p.bucket, 0);
    std::vector<std::int32_t> image_groups(p.bucket, -1);
    std::vector<std::int64_t> token_types_kernel(p.bucket, 0);
    std::vector<std::int64_t> image_groups_kernel(p.bucket, -1);
    std::vector<std::int8_t> prefix_visible(p.bucket, 0);
    std::size_t image_token_count = 0;
    std::int32_t image_group = -1;
    bool previous_image = false;
    std::int64_t valid_position = 0;
    std::vector<std::int64_t> prefix_positions(p.bucket, 0);
    std::size_t effective_prefix = 0;
    for (std::size_t index = 0; index < request.prefix_len; ++index) {
        const std::int64_t id = request.input_ids[index];
        const bool valid = request.attention_mask[index] != 0;
        const std::int64_t type = request.token_type_ids[index];
        if (type != 0 && type != 1) {
            throw std::invalid_argument("token_type_ids must contain only 0 or 1");
        }
        ids[index] = id;
        attention[index] = valid ? 1 : 0;
        key_valid[index] = valid ? 1 : 0;
        token_types[index] = static_cast<std::int8_t>(type);
        token_types_kernel[index] = type;
        const bool image = type == 1;
        if (image && !previous_image) {
            ++image_group;
        }
        image_groups[index] = image ? image_group : -1;
        image_groups_kernel[index] = image ? image_group : -1;
        previous_image = image;
        valid_position += valid ? 1 : 0;
        prefix_positions[index] = std::max<std::int64_t>(valid_position - 1, 0);
        prefix_visible[index] = valid && id != kPadTokenId ? 1 : 0;
        effective_prefix += static_cast<std::size_t>(prefix_visible[index] != 0);
        image_token_count += static_cast<std::size_t>(id == kImageTokenId);
    }
    for (std::size_t index = request.prefix_len; index < p.bucket; ++index) {
        prefix_positions[index] = std::max<std::int64_t>(valid_position - 1, 0);
    }
    if (image_token_count != image_count_ * kImageTokens) {
        throw std::invalid_argument(
            "request image token count differs from configured camera count");
    }
    if (thor_fp8_) {
        bool padding = false;
        std::vector<std::size_t> image_lengths(image_count_, 0);
        for (std::size_t index = 0; index < request.prefix_len; ++index) {
            padding = padding || attention[index] == 0;
            if (padding && attention[index] != 0) {
                throw std::invalid_argument(
                    "thorFP8 requires a leading-valid, right-padded attention mask");
            }
            if ((ids[index] == kImageTokenId) != (token_types[index] == 1)) {
                throw std::invalid_argument("thorFP8 image token IDs and token types must agree");
            }
            if (token_types[index] == 1) {
                const auto group = image_groups[index];
                if (padding || group < 0 ||
                    static_cast<std::size_t>(group) >= image_lengths.size()) {
                    throw std::invalid_argument(
                        "thorFP8 image groups must match the configured camera count");
                }
                ++image_lengths[group];
            }
        }
        if (std::any_of(image_lengths.begin(), image_lengths.end(),
                        [](std::size_t length) { return length != kImageTokens; })) {
            throw std::invalid_argument(
                "thorFP8 requires one contiguous 256-token group per image");
        }
    }

    std::vector<std::int32_t> prefix_attention_block_metadata;
    std::vector<std::int32_t> prefix_attention_native_block_metadata;
    if (!thor_fp8_) {
        // Thor FA2 builds its own compact metadata from the current mask and token
        // types on the GPU; neither CPU block layout is consumed by that path.
        prefix_attention_block_metadata =
            flex_attention::BuildBlockMetadata(p.bucket, key_valid, token_types, image_groups);
        prefix_attention_native_block_metadata = flex_attention::BuildNativeBlockMetadata(
            p.bucket, key_valid, token_types, image_groups);
    }

    std::vector<std::uint16_t> noise(action_elements_);
    std::vector<std::uint16_t> action_mask(kActionDimension);
    for (std::size_t action = 0; action < kActionDimension; ++action) {
        action_mask[action] = FloatToBfloat16(request.action_mask[action]);
    }
    for (std::size_t index = 0; index < action_elements_; ++index) {
        const std::size_t action = index % kActionDimension;
        const float value =
            request.action_mask[action] == 0.0F ? 0.0F : request.diffusion_noise[index];
        noise[index] = FloatToBfloat16(
            public_fp32_ ? Bfloat16ToFloat(FloatToBfloat16(request.diffusion_noise[index])) *
                               request.action_mask[action]
                         : value);
    }
    std::vector<std::int64_t> suffix_positions(suffix_length_);
    for (std::size_t token = 0; token < suffix_length_; ++token) {
        suffix_positions[token] = static_cast<std::int64_t>(effective_prefix + token);
    }

    auto prefix_cos_sliding = GatherRope(rope_sliding_cos_, prefix_positions);
    auto prefix_sin_sliding = GatherRope(rope_sliding_sin_, prefix_positions);
    auto prefix_cos_full = GatherRope(rope_full_cos_, prefix_positions);
    auto prefix_sin_full = GatherRope(rope_full_sin_, prefix_positions);
    auto suffix_cos_sliding = GatherRope(rope_sliding_cos_, suffix_positions);
    auto suffix_sin_sliding = GatherRope(rope_sliding_sin_, suffix_positions);
    auto suffix_cos_full = GatherRope(rope_full_cos_, suffix_positions);
    auto suffix_sin_full = GatherRope(rope_full_sin_, suffix_positions);
    const auto prepare_finish = std::chrono::steady_clock::now();

    CheckCuda(cudaEventRecord(input_upload_start_.get(), stream_), "record input-upload start");
    Upload(ids, p.input_ids, stream_, "upload input_ids");
    Upload(key_valid, p.key_valid, stream_, "upload Prefix key mask");
    if (thor_fp8_)
        Upload(attention, p.attention_mask_i64, stream_, "upload thorFP8 attention mask");
    Upload(token_types_kernel, p.token_type, stream_, "upload token types");
    Upload(image_groups_kernel, p.image_groups, stream_, "upload image groups");
    Upload(token_types, p.token_type_native, stream_, "upload native attention token types");
    Upload(image_groups, p.image_groups_native, stream_, "upload native attention image groups");
    if (!thor_fp8_) {
        Upload(std::vector<std::int64_t>{0}, p.prefix_attention_query_offset, stream_,
               "upload Prefix attention query offset");
        Upload(prefix_attention_block_metadata, p.prefix_attention_block_metadata, stream_,
               "upload Prefix FlexAttention block metadata");
        Upload(prefix_attention_native_block_metadata, p.prefix_attention_native_block_metadata,
               stream_, "upload Prefix native attention block metadata");
    }
    Upload(prefix_visible, p.prefix_visible, stream_, "upload suffix Prefix-visible mask");
    Upload(prefix_cos_sliding, p.prefix_cos_sliding, stream_, "upload Prefix sliding cosine");
    Upload(prefix_sin_sliding, p.prefix_sin_sliding, stream_, "upload Prefix sliding sine");
    Upload(prefix_cos_full, p.prefix_cos_full, stream_, "upload Prefix full cosine");
    Upload(prefix_sin_full, p.prefix_sin_full, stream_, "upload Prefix full sine");
    Upload(suffix_cos_sliding, p.suffix_cos_sliding, stream_, "upload suffix sliding cosine");
    Upload(suffix_sin_sliding, p.suffix_sin_sliding, stream_, "upload suffix sliding sine");
    Upload(suffix_cos_full, p.suffix_cos_full, stream_, "upload suffix full cosine");
    Upload(suffix_sin_full, p.suffix_sin_full, stream_, "upload suffix full sine");
    Upload(noise, p.action_a, stream_, "upload diffusion noise");
    Upload(action_mask, p.action_mask, stream_, "upload action mask");
    CheckCuda(cudaEventRecord(vision_start_.get(), stream_), "record vision start");
    CheckCuda(cudaMemcpyAsync(vision_input_fp16_.get(), request.images,
                              image_input_elements_ * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                              stream_),
              "upload vision input");
    std::string error;
    if (!vision_engine_->SetTensorAddress("pixel_values", vision_input_fp16_.get(), &error) ||
        !vision_engine_->SetTensorAddress("image_features", p.image_features_fp16.get(), &error) ||
        !vision_engine_->Enqueue(stream_, &error)) {
        throw std::runtime_error(error);
    }
    CheckCuda(cudaEventRecord(vision_end_.get(), stream_), "record vision end");
    return std::chrono::duration<double, std::milli>(prepare_finish - prepare_start).count();
}

void RuntimeImpl::RunPrefix(GraphProfile& p) {
    if (public_fp32_) {
        // Every supported bucket is <=1024, below Gemma3's 4096-token window;
        // full and sliding prefix layers therefore share this exact visibility.
        // The mask kernel is captured and reads the current request's static
        // buffers before attention, including on subsequent Graph replays.
        CheckCuda(LaunchPublicPrefixAttentionBias(
                      stream_, p.bucket, static_cast<const std::int8_t*>(p.key_valid.get()),
                      static_cast<const std::int8_t*>(p.token_type_native.get()),
                      static_cast<const std::int32_t*>(p.image_groups_native.get()),
                      static_cast<std::uint16_t*>(p.public_prefix_attention_bias.get()), false),
                  "build public Prefix attention bias");
    }
    const auto& k = *p.kernels;
    const CUstream driver_stream = reinterpret_cast<CUstream>(stream_);
    const auto& embedding = RequireWeight(*weights_, "language.embed_tokens.weight");
    CheckDriver(k.fp16_to_bf16(driver_stream, p.image_features_fp16.driver(),
                               p.image_features_bf16.driver()),
                "convert image features to BF16");
    CheckDriver(k.embedding(driver_stream, p.input_ids.driver(),
                            reinterpret_cast<CUdeviceptr>(embedding.data), p.hidden_a.driver()),
                "Prefix embedding");
    CheckDriver(k.image_merge(driver_stream, p.input_ids.driver(), p.image_features_bf16.driver(),
                              p.hidden_a.driver()),
                "Prefix image merge");
#ifdef DM05_ENABLE_THOR_FP8
    if (p.thor) {
        p.thor->Prefix(*weights_, p.hidden_a.get(), p.prefix_keys.get(), p.prefix_values.get(),
                       p.prefix_cos_sliding.get(), p.prefix_sin_sliding.get(),
                       p.prefix_cos_full.get(), p.prefix_sin_full.get(), p.attention_mask_i64.get(),
                       p.token_type.get(), p.image_groups.get(), stream_);
        return;
    }
#endif
    if (debug_dump_directory_.has_value()) {
        CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_input.get(), p.hidden_a.get(),
                                  p.debug_prefix_layer0_input.bytes(), cudaMemcpyDeviceToDevice,
                                  stream_),
                  "capture Prefix layer-0 input debug stage");
    }

    DeviceBuffer* hidden_current = &p.hidden_a;
    DeviceBuffer* hidden_next = &p.hidden_b;
    const std::size_t cache_elements = kKeyValueHeads * p.bucket * kHeadDimension;
    std::string error;
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const std::string prefix = "language.layers." + std::to_string(layer);
        const auto& input_norm = RequireWeight(*weights_, prefix + ".input_norm.weight");
        const auto& qkv_weight = RequireWeight(*weights_, prefix + ".attn.qkv.weight");
        const auto& q_norm = RequireWeight(*weights_, prefix + ".attn.q_norm.weight");
        const auto& k_norm = RequireWeight(*weights_, prefix + ".attn.k_norm.weight");
        const auto& output_weight = RequireWeight(*weights_, prefix + ".attn.o.weight");
        const auto& post_attention =
            RequireWeight(*weights_, prefix + ".post_attention_norm.weight");
        const auto& pre_feedforward =
            RequireWeight(*weights_, prefix + ".pre_feedforward_norm.weight");
        const auto& post_feedforward =
            RequireWeight(*weights_, prefix + ".post_feedforward_norm.weight");
        const CUdeviceptr key = Bf16Offset(p.prefix_keys, layer * cache_elements);
        const CUdeviceptr value = Bf16Offset(p.prefix_values, layer * cache_elements);

        CheckDriver(k.input_rmsnorm(driver_stream, hidden_current->driver(),
                                    reinterpret_cast<CUdeviceptr>(input_norm.data),
                                    p.normalized.driver()),
                    "Prefix input RMSNorm");
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_prenorm.get(), p.normalized.get(),
                                      p.debug_prefix_layer0_prenorm.bytes(),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 prenorm debug stage");
        }
        const bool qkv_ok =
            public_fp32_ ? public_qkv_->Run(p.normalized.get(), qkv_weight.data, p.prefix_qkv.get(),
                                            p.bucket, kLanguageHidden, &error)
                         : p.prefix_qkv_plan->Run(*cublas_, p.normalized.get(), qkv_weight.data,
                                                  p.prefix_qkv.get(), stream_, &error);
        if (!qkv_ok) {
            throw std::runtime_error(error);
        }
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_qkv.get(), p.prefix_qkv.get(),
                                      p.debug_prefix_layer0_qkv.bytes(), cudaMemcpyDeviceToDevice,
                                      stream_),
                      "capture Prefix layer-0 QKV debug stage");
        }
        const bool full_attention = (layer + 1U) % 6U == 0U;
        const auto& cosine = full_attention ? p.prefix_cos_full : p.prefix_cos_sliding;
        const auto& sine = full_attention ? p.prefix_sin_full : p.prefix_sin_sliding;
        if (public_fp32_) {
            CheckCuda(PublicPrefixQkNormRope(p.prefix_qkv.get(), q_norm.data, k_norm.data,
                                             cosine.get(), sine.get(), p.prefix_query.get(),
                                             reinterpret_cast<void*>(key),
                                             reinterpret_cast<void*>(value), p.bucket, stream_),
                      "Public prefix QKV/QKNorm/RoPE");
        } else {
            CheckDriver(k.qkv_qknorm_rope(driver_stream, p.prefix_qkv.driver(),
                                          reinterpret_cast<CUdeviceptr>(q_norm.data),
                                          reinterpret_cast<CUdeviceptr>(k_norm.data),
                                          cosine.driver(), sine.driver(), p.prefix_query.driver(),
                                          key, value),
                        "Prefix QKV/QKNorm/RoPE");
        }
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_query.get(), p.prefix_query.get(),
                                      p.debug_prefix_layer0_query.bytes(), cudaMemcpyDeviceToDevice,
                                      stream_),
                      "capture Prefix layer-0 query debug stage");
            CheckCuda(cudaMemcpyAsync(
                          p.debug_prefix_layer0_key.get(), reinterpret_cast<const void*>(key),
                          p.debug_prefix_layer0_key.bytes(), cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 key debug stage");
            CheckCuda(cudaMemcpyAsync(
                          p.debug_prefix_layer0_value.get(), reinterpret_cast<const void*>(value),
                          p.debug_prefix_layer0_value.bytes(), cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 value debug stage");
        }
        if (public_fp32_) {
            CheckCuda(LaunchPublicPrefixAttention(
                          stream_, p.bucket,
                          static_cast<const std::uint16_t*>(p.prefix_query.get()),
                          reinterpret_cast<const std::uint16_t*>(key),
                          reinterpret_cast<const std::uint16_t*>(value),
                          static_cast<const std::uint16_t*>(p.public_prefix_attention_bias.get()),
                          static_cast<std::uint16_t*>(p.prefix_attention.get()),
                          static_cast<float*>(p.public_prefix_attention_accumulation.get())),
                      "public Prefix CUTLASS attention");
        } else if (k.attention_native != nullptr) {
            CheckDriver(k.attention_native(driver_stream, p.prefix_query.driver(), key, value,
                                           p.key_valid.driver(), p.token_type_native.driver(),
                                           p.image_groups_native.driver(),
                                           p.prefix_attention_native_block_metadata.driver(),
                                           p.prefix_attention.driver()),
                        "Prefix native GQA attention");
        } else {
            const auto attention_metadata_layout = flex_attention::MetadataLayout(p.bucket);
            const auto attention_kernel = full_attention ? k.attention_full : k.attention_sliding;
            CheckDriver(
                attention_kernel(
                    driver_stream, p.prefix_query.driver(), key, value,
                    p.prefix_attention_lse.driver(), p.prefix_attention_max.driver(),
                    p.prefix_attention_block_metadata.driver() +
                        attention_metadata_layout.partial_count_offset * sizeof(std::int32_t),
                    p.prefix_attention_block_metadata.driver() +
                        attention_metadata_layout.partial_index_offset * sizeof(std::int32_t),
                    p.prefix_attention_block_metadata.driver() +
                        attention_metadata_layout.full_count_offset * sizeof(std::int32_t),
                    p.prefix_attention_block_metadata.driver() +
                        attention_metadata_layout.full_index_offset * sizeof(std::int32_t),
                    p.prefix_attention_query_offset.driver(), p.token_type.driver(),
                    p.image_groups.driver(), p.key_valid.driver(),
                    p.prefix_attention_flex.driver()),
                "Prefix exact FlexAttention");
            CheckDriver(k.attention_head_to_token(driver_stream, p.prefix_attention_flex.driver(),
                                                  p.prefix_attention.driver()),
                        "Prefix attention head-to-token transpose");
        }
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_attention.get(),
                                      p.prefix_attention.get(),
                                      p.debug_prefix_layer0_attention.bytes(),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 attention debug stage");
        }
        const bool output_ok =
            public_fp32_
                ? public_qkv_->RunOutputProjection(
                      p.prefix_attention.get(), public_prefix_output_weights_[layer]->get(),
                      p.attention_projection.get(), p.actual_prefix_len, p.bucket, &error)
                : p.prefix_output_plan->Run(*cublas_, p.prefix_attention.get(), output_weight.data,
                                            p.attention_projection.get(), stream_, &error);
        if (!output_ok) {
            throw std::runtime_error(error);
        }
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_attention_projection.get(),
                                      p.attention_projection.get(),
                                      p.debug_prefix_layer0_attention_projection.bytes(),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 attention projection debug stage");
        }
        if (public_fp32_) {
            CheckCuda(PublicPrefixPostAttentionNorm(p.attention_projection.get(),
                                                    hidden_current->get(), post_attention.data,
                                                    pre_feedforward.data, p.prefix_residual.get(),
                                                    p.prefix_mlp_input.get(), p.bucket, stream_),
                      "Public Prefix post-attention norms");
        } else {
            CheckDriver(k.attn_postnorm_residual_prenorm(
                            driver_stream, p.attention_projection.driver(),
                            hidden_current->driver(),
                            reinterpret_cast<CUdeviceptr>(post_attention.data),
                            reinterpret_cast<CUdeviceptr>(pre_feedforward.data),
                            p.prefix_residual.driver(), p.prefix_mlp_input.driver()),
                        "Prefix post-attention norms");
        }
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_post_attention_residual.get(),
                                      p.prefix_residual.get(),
                                      p.debug_prefix_layer0_post_attention_residual.bytes(),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 post-attention residual debug stage");
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_mlp_input.get(),
                                      p.prefix_mlp_input.get(),
                                      p.debug_prefix_layer0_mlp_input.bytes(),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 MLP input debug stage");
        }
        if (prefix_bf16_) {
            if (public_fp32_) {
                if (!public_qkv_->RunPrefixMlpProjection(
                        p.prefix_mlp_input.get(), public_prefix_mlp_weights_[0][layer]->get(),
                        p.prefix_mlp_gate.get(), p.actual_prefix_len, p.bucket, kLanguageHidden,
                        kLanguageIntermediate, &error) ||
                    !public_qkv_->RunPrefixMlpProjection(
                        p.prefix_mlp_input.get(), public_prefix_mlp_weights_[1][layer]->get(),
                        p.prefix_mlp_up.get(), p.actual_prefix_len, p.bucket, kLanguageHidden,
                        kLanguageIntermediate, &error)) {
                    throw std::runtime_error(error);
                }
            } else {
                const std::string prefix = "language.layers." + std::to_string(layer) + ".mlp.";
                const auto& gate_weight = RequireWeight(*weights_, prefix + "gate.weight");
                const auto& up_weight = RequireWeight(*weights_, prefix + "up.weight");
                if (!p.prefix_mlp_gate_up_plan->Run(*cublas_, p.prefix_mlp_input.get(),
                                                    gate_weight.data, p.prefix_mlp_gate.get(),
                                                    stream_, &error) ||
                    !p.prefix_mlp_gate_up_plan->Run(*cublas_, p.prefix_mlp_input.get(),
                                                    up_weight.data, p.prefix_mlp_up.get(), stream_,
                                                    &error)) {
                    throw std::runtime_error(error);
                }
            }
            CheckCuda(PrefixGeluMultiplyBf16(p.prefix_mlp_gate.get(), p.prefix_mlp_up.get(),
                                             p.prefix_mlp_hidden.get(),
                                             p.bucket * kLanguageIntermediate, stream_),
                      "Prefix BF16 tanh-GELU and multiply");
            const bool mlp_ok =
                public_fp32_
                    ? public_qkv_->RunPrefixMlpProjection(
                          p.prefix_mlp_hidden.get(), public_prefix_mlp_weights_[2][layer]->get(),
                          p.prefix_mlp_output_bf16.get(), p.actual_prefix_len, p.bucket,
                          kLanguageIntermediate, kLanguageHidden, &error)
                    : p.prefix_mlp_down_plan->Run(
                          *cublas_, p.prefix_mlp_hidden.get(),
                          RequireWeight(*weights_, "language.layers." + std::to_string(layer) +
                                                       ".mlp.down.weight")
                              .data,
                          p.prefix_mlp_output_bf16.get(), stream_, &error);
            if (!mlp_ok) {
                throw std::runtime_error(error);
            }
        } else {
            CheckDriver(k.bf16_to_fp16(driver_stream, p.prefix_mlp_input.driver(),
                                       p.prefix_mlp_input_fp16.driver()),
                        "Prefix MLP BF16-to-FP16");
            if (!mlp_engines_[layer]->EnqueueContext(p.prefix_mlp_context_ids.at(layer), stream_,
                                                     &error)) {
                throw std::runtime_error(error);
            }
            CheckDriver(k.fp16_to_bf16(driver_stream, p.prefix_mlp_output_fp16.driver(),
                                       p.prefix_mlp_output_bf16.driver()),
                        "Prefix MLP FP16-to-BF16");
        }
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_mlp_output.get(),
                                      p.prefix_mlp_output_bf16.get(),
                                      p.debug_prefix_layer0_mlp_output.bytes(),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 MLP output debug stage");
        }
        if (public_fp32_) {
            CheckCuda(PublicPrefixPostFeedForwardNorm(
                          p.prefix_mlp_output_bf16.get(), p.prefix_residual.get(),
                          post_feedforward.data, hidden_next->get(), p.bucket, stream_),
                      "Public prefix post-FFN norm/residual");
        } else {
            CheckDriver(
                k.post_ffn_norm_residual(
                    driver_stream, p.prefix_mlp_output_bf16.driver(), p.prefix_residual.driver(),
                    reinterpret_cast<CUdeviceptr>(post_feedforward.data), hidden_next->driver()),
                "Prefix post-FFN norm/residual");
        }
        if (debug_dump_directory_.has_value() && layer == 0U) {
            CheckCuda(cudaMemcpyAsync(p.debug_prefix_layer0_hidden_output.get(), hidden_next->get(),
                                      p.debug_prefix_layer0_hidden_output.bytes(),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture Prefix layer-0 hidden output debug stage");
        }
        std::swap(hidden_current, hidden_next);
    }
}

std::size_t RuntimeImpl::RunSuffix(GraphProfile& p) {
    const auto& k = *p.kernels;
    const CUstream driver_stream = reinterpret_cast<CUstream>(stream_);
    const std::size_t cache_elements = kKeyValueHeads * p.bucket * kHeadDimension;
    const auto& action_input_weight = RequireWeight(*weights_, "action.input.weight");
    const auto& action_input_bias = RequireWeight(*weights_, "action.input.bias");
    const auto& action_output_weight = RequireWeight(*weights_, "action.output.weight");
    const auto& action_output_bias = RequireWeight(*weights_, "action.output.bias");
    DeviceBuffer* action_current = &p.action_a;
    DeviceBuffer* action_next = &p.action_b;
    DeviceBuffer* suffix_current = &p.suffix_a;
    DeviceBuffer* suffix_next = &p.suffix_b;
    std::string error;
    for (std::size_t step = 0; step < diffusion_steps_; ++step) {
        if (public_fp32_) {
            CheckCuda(PublicBf16ToFp32(action_current->get(), p.public_action_input_fp32.get(),
                                       action_elements_, stream_),
                      "public action input BF16-to-FP32");
            if (!public_action_input_plan_->Run(
                    *cublas_, p.public_action_input_fp32.get(), public_action_input_weight_.get(),
                    p.public_suffix_input_fp32.get(), stream_, &error)) {
                throw std::runtime_error(error);
            }
            CheckCuda(PublicFp32ToBf16(p.public_suffix_input_fp32.get(), suffix_current->get(),
                                       suffix_hidden_elements_, stream_),
                      "public action input FP32 projection to BF16");
        } else if (snapflow_) {
            if (!suffix_action_input_bias_plan_->Run(*cublas_, action_current->get(),
                                                     action_input_weight.data,
                                                     suffix_current->get(), stream_, &error)) {
                throw std::runtime_error(error);
            }
        } else {
            if (!suffix_action_input_plan_->Run(*cublas_, action_current->get(),
                                                action_input_weight.data, suffix_current->get(),
                                                stream_, &error)) {
                throw std::runtime_error(error);
            }
            CheckDriver(suffix_kernels_->action_input_bias(
                            driver_stream, suffix_current->driver(),
                            reinterpret_cast<CUdeviceptr>(action_input_bias.data),
                            suffix_current->driver()),
                        "action input bias");
        }
        const bool capture_debug_stages =
            debug_dump_directory_.has_value() && step + 1U == diffusion_steps_;
        if (capture_debug_stages) {
            CheckCuda(cudaMemcpyAsync(p.debug_suffix_stages.get(), suffix_current->get(),
                                      suffix_hidden_elements_ * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture suffix input projection debug stage");
        }
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const std::string prefix = "action.layers." + std::to_string(layer);
#ifdef DM05_ENABLE_THOR_FP8
            if (p.thor) {
                const std::size_t offset = (layer * kDiffusionSteps + step) * kModulation;
                const bool full = (layer + 1) % 6 == 0;
                p.thor->SuffixLayer(
                    layer, *weights_, suffix_current->get(), suffix_next->get(),
                    reinterpret_cast<const void*>(Bf16Offset(input_modulations_, offset)),
                    reinterpret_cast<const void*>(Bf16Offset(mlp_modulations_, offset)),
                    layer + 1 < kLayers
                        ? reinterpret_cast<const void*>(Bf16Offset(
                              input_modulations_, offset + kDiffusionSteps * kModulation))
                        : nullptr,
                    (full ? p.suffix_cos_full : p.suffix_cos_sliding).get(),
                    (full ? p.suffix_sin_full : p.suffix_sin_sliding).get(),
                    reinterpret_cast<const void*>(
                        Bf16Offset(p.prefix_keys, layer * cache_elements)),
                    reinterpret_cast<const void*>(
                        Bf16Offset(p.prefix_values, layer * cache_elements)),
                    p.prefix_visible.get(), stream_);
                if (capture_debug_stages) {
                    CheckCuda(
                        cudaMemcpyAsync(
                            reinterpret_cast<void*>(Bf16Offset(
                                p.debug_suffix_stages, (layer + 1U) * suffix_hidden_elements_)),
                            suffix_next->get(), suffix_hidden_elements_ * sizeof(std::uint16_t),
                            cudaMemcpyDeviceToDevice, stream_),
                        "capture thorFP8 suffix stage");
                }
                std::swap(suffix_current, suffix_next);
                continue;
            }
#endif
            const auto& qkv_weight = RequireWeight(*weights_, prefix + ".attn.qkv.weight");
            const auto& q_norm = RequireWeight(*weights_, prefix + ".attn.q_norm.weight");
            const auto& k_norm = RequireWeight(*weights_, prefix + ".attn.k_norm.weight");
            const auto& output_weight = RequireWeight(*weights_, prefix + ".attn.o.weight");
            const auto& post_attention =
                RequireWeight(*weights_, prefix + ".post_attention_norm.weight");
            const auto& gate_weight = RequireWeight(*weights_, prefix + ".mlp.gate.weight");
            const auto& up_weight = RequireWeight(*weights_, prefix + ".mlp.up.weight");
            const auto& down_weight = RequireWeight(*weights_, prefix + ".mlp.down.weight");
            const auto& post_feedforward =
                RequireWeight(*weights_, prefix + ".post_feedforward_norm.weight");
            const std::size_t modulation_offset = (layer * kDiffusionSteps + step) * kModulation;
            const CUdeviceptr input_modulation = Bf16Offset(input_modulations_, modulation_offset);
            const CUdeviceptr mlp_modulation = Bf16Offset(mlp_modulations_, modulation_offset);
            const CUdeviceptr prefix_key = Bf16Offset(p.prefix_keys, layer * cache_elements);
            const CUdeviceptr prefix_value = Bf16Offset(p.prefix_values, layer * cache_elements);
            const bool capture_layer0_debug = capture_debug_stages && layer == 0U;

            if (public_fp32_) {
                CheckCuda(PublicSuffixAdaptiveNorm(suffix_current->get(),
                                                   reinterpret_cast<const void*>(input_modulation),
                                                   p.suffix_prenorm.get(), suffix_length_, stream_),
                          "public suffix input AdaRMSNorm");
            } else {
                CheckDriver(
                    suffix_kernels_->input_adarmsnorm(driver_stream, suffix_current->driver(),
                                                      input_modulation, p.suffix_prenorm.driver()),
                    "suffix input AdaRMSNorm");
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_prenorm.get(), p.suffix_prenorm.get(),
                                          p.debug_layer0_prenorm.bytes(), cudaMemcpyDeviceToDevice,
                                          stream_),
                          "capture suffix layer-0 prenorm debug stage");
            }
            const bool qkv_ok =
                public_fp32_
                    ? public_qkv_->Run(p.suffix_prenorm.get(), qkv_weight.data, p.suffix_qkv.get(),
                                       suffix_length_, kActionHidden, &error)
                    : suffix_qkv_plan_->Run(*cublas_, p.suffix_prenorm.get(), qkv_weight.data,
                                            p.suffix_qkv.get(), stream_, &error);
            if (!qkv_ok) {
                throw std::runtime_error(error);
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_qkv.get(), p.suffix_qkv.get(),
                                          p.debug_layer0_qkv.bytes(), cudaMemcpyDeviceToDevice,
                                          stream_),
                          "capture suffix layer-0 QKV debug stage");
            }
            const bool full_attention = (layer + 1U) % 6U == 0U;
            const auto& cosine = full_attention ? p.suffix_cos_full : p.suffix_cos_sliding;
            const auto& sine = full_attention ? p.suffix_sin_full : p.suffix_sin_sliding;
            if (public_fp32_) {
                CheckCuda(PublicPrefixQkNormRope(p.suffix_qkv.get(), q_norm.data, k_norm.data,
                                                 cosine.get(), sine.get(), p.suffix_query.get(),
                                                 p.suffix_key.get(), p.suffix_value.get(),
                                                 suffix_length_, stream_),
                          "public suffix QKV/QKNorm/RoPE");
            } else {
                CheckDriver(suffix_kernels_->qkv_qknorm_rope(
                                driver_stream, p.suffix_qkv.driver(),
                                reinterpret_cast<CUdeviceptr>(q_norm.data),
                                reinterpret_cast<CUdeviceptr>(k_norm.data), cosine.driver(),
                                sine.driver(), p.suffix_query.driver(), p.suffix_key.driver(),
                                p.suffix_value.driver()),
                            "suffix QKV/QKNorm/RoPE");
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_query.get(), p.suffix_query.get(),
                                          p.debug_layer0_query.bytes(), cudaMemcpyDeviceToDevice,
                                          stream_),
                          "capture suffix layer-0 query debug stage");
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_key.get(), p.suffix_key.get(),
                                          p.debug_layer0_key.bytes(), cudaMemcpyDeviceToDevice,
                                          stream_),
                          "capture suffix layer-0 key debug stage");
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_value.get(), p.suffix_value.get(),
                                          p.debug_layer0_value.bytes(), cudaMemcpyDeviceToDevice,
                                          stream_),
                          "capture suffix layer-0 value debug stage");
            }
            if (public_fp32_) {
                CheckCuda(
                    LaunchPublicSuffixAttention(
                        stream_, p.bucket, p.actual_prefix_len, suffix_length_,
                        static_cast<const std::uint16_t*>(p.suffix_query.get()),
                        reinterpret_cast<const std::uint16_t*>(prefix_key),
                        reinterpret_cast<const std::uint16_t*>(prefix_value),
                        static_cast<const std::uint16_t*>(p.suffix_key.get()),
                        static_cast<const std::uint16_t*>(p.suffix_value.get()),
                        static_cast<const std::int8_t*>(p.prefix_visible.get()),
                        static_cast<std::uint16_t*>(public_suffix_attention_workspace_[0]->get()),
                        static_cast<std::uint16_t*>(public_suffix_attention_workspace_[1]->get()),
                        static_cast<std::uint16_t*>(public_suffix_attention_workspace_[2]->get()),
                        static_cast<std::uint16_t*>(p.suffix_attention.get()),
                        static_cast<float*>(public_suffix_attention_workspace_[3]->get())),
                    "public suffix attention");
            } else {
                CheckDriver(k.suffix_qk_logits(driver_stream, p.suffix_query.driver(), prefix_key,
                                               p.suffix_key.driver(), p.prefix_visible.driver(),
                                               p.suffix_logits.driver()),
                            "suffix QK logits");
                if (capture_layer0_debug) {
                    CheckCuda(cudaMemcpyAsync(p.debug_layer0_logits.get(), p.suffix_logits.get(),
                                              p.debug_layer0_logits.bytes(),
                                              cudaMemcpyDeviceToDevice, stream_),
                              "capture suffix layer-0 logits debug stage");
                }
                CheckDriver(k.suffix_softmax(driver_stream, p.suffix_logits.driver(),
                                             p.suffix_probabilities.driver()),
                            "suffix softmax");
                if (capture_layer0_debug) {
                    CheckCuda(cudaMemcpyAsync(p.debug_layer0_probabilities.get(),
                                              p.suffix_probabilities.get(),
                                              p.debug_layer0_probabilities.bytes(),
                                              cudaMemcpyDeviceToDevice, stream_),
                              "capture suffix layer-0 probabilities debug stage");
                }
                CheckDriver(k.suffix_attn_value(driver_stream, p.suffix_probabilities.driver(),
                                                prefix_value, p.suffix_value.driver(),
                                                p.suffix_attention.driver()),
                            "suffix attention value");
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_attention.get(), p.suffix_attention.get(),
                                          p.debug_layer0_attention.bytes(),
                                          cudaMemcpyDeviceToDevice, stream_),
                          "capture suffix layer-0 attention debug stage");
            }
            if (public_fp32_) {
                if (!public_qkv_->RunSuffixOutputProjection(
                        p.suffix_attention.get(), public_suffix_output_weights_[layer]->get(),
                        p.suffix_residual.get(), suffix_length_, &error)) {
                    throw std::runtime_error(error);
                }
            } else if (!suffix_output_plan_->Run(*cublas_, p.suffix_attention.get(),
                                                 output_weight.data, p.suffix_residual.get(),
                                                 stream_, &error)) {
                throw std::runtime_error(error);
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_attention_projection.get(),
                                          p.suffix_residual.get(),
                                          p.debug_layer0_attention_projection.bytes(),
                                          cudaMemcpyDeviceToDevice, stream_),
                          "capture suffix layer-0 attention projection debug stage");
            }
            if (public_fp32_) {
                CheckCuda(
                    PublicSuffixPostAttentionNorm(
                        p.suffix_residual.get(), suffix_current->get(),
                        reinterpret_cast<const void*>(input_modulation + 2U * kActionHidden * 2U),
                        post_attention.data, reinterpret_cast<const void*>(mlp_modulation),
                        p.suffix_residual.get(), p.suffix_mlp_input.get(), suffix_length_, stream_),
                    "public suffix post-attention norms");
            } else {
                CheckDriver(suffix_kernels_->attn_postnorm_residual_prenorm(
                                driver_stream, p.suffix_residual.driver(), suffix_current->driver(),
                                input_modulation + 2U * kActionHidden * 2U,
                                reinterpret_cast<CUdeviceptr>(post_attention.data), mlp_modulation,
                                p.suffix_residual.driver(), p.suffix_mlp_input.driver()),
                            "suffix post-attention norms");
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_post_attention_residual.get(),
                                          p.suffix_residual.get(),
                                          p.debug_layer0_post_attention_residual.bytes(),
                                          cudaMemcpyDeviceToDevice, stream_),
                          "capture suffix layer-0 post-attention residual debug stage");
                CheckCuda(cudaMemcpyAsync(p.debug_layer0_mlp_input.get(), p.suffix_mlp_input.get(),
                                          p.debug_layer0_mlp_input.bytes(),
                                          cudaMemcpyDeviceToDevice, stream_),
                          "capture suffix layer-0 MLP input debug stage");
            }
            if (public_fp32_) {
                // Attention has consumed QKV, and its diagnostic copy is already queued
                // on this stream. Reuse that exact-size buffer for gate. The existing
                // pointwise GELU kernel can overwrite up element-by-element in place.
                static_assert(kQkvHidden == kIntermediate);
                if (!public_qkv_->RunSuffixMlpProjection(
                        p.suffix_mlp_input.get(), public_suffix_mlp_weights_[0][layer]->get(),
                        p.suffix_qkv.get(), suffix_length_, kActionHidden, kIntermediate, &error) ||
                    !public_qkv_->RunSuffixMlpProjection(
                        p.suffix_mlp_input.get(), public_suffix_mlp_weights_[1][layer]->get(),
                        p.suffix_mlp_hidden.get(), suffix_length_, kActionHidden, kIntermediate,
                        &error)) {
                    throw std::runtime_error(error);
                }
                CheckCuda(PrefixGeluMultiplyBf16(p.suffix_qkv.get(), p.suffix_mlp_hidden.get(),
                                                 p.suffix_mlp_hidden.get(),
                                                 suffix_length_ * kIntermediate, stream_),
                          "public suffix GELU/multiply BF16 boundaries");
            } else {
                CheckDriver(
                    suffix_kernels_->geglu_gate_up(driver_stream, p.suffix_mlp_input.driver(),
                                                   reinterpret_cast<CUdeviceptr>(gate_weight.data),
                                                   reinterpret_cast<CUdeviceptr>(up_weight.data),
                                                   p.suffix_mlp_hidden.driver()),
                    "suffix GeGLU gate/up");
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(
                              p.debug_layer0_mlp_hidden.get(), p.suffix_mlp_hidden.get(),
                              p.debug_layer0_mlp_hidden.bytes(), cudaMemcpyDeviceToDevice, stream_),
                          "capture suffix layer-0 MLP hidden debug stage");
            }
            if (public_fp32_) {
                if (!public_qkv_->RunSuffixMlpProjection(
                        p.suffix_mlp_hidden.get(), public_suffix_mlp_weights_[2][layer]->get(),
                        p.suffix_mlp_output.get(), suffix_length_, kIntermediate, kActionHidden,
                        &error)) {
                    throw std::runtime_error(error);
                }
            } else {
                CheckDriver(
                    suffix_kernels_->mlp_down(driver_stream, p.suffix_mlp_hidden.driver(),
                                              reinterpret_cast<CUdeviceptr>(down_weight.data),
                                              p.suffix_mlp_output.driver()),
                    "suffix MLP down");
            }
            if (capture_layer0_debug) {
                CheckCuda(cudaMemcpyAsync(
                              p.debug_layer0_mlp_output.get(), p.suffix_mlp_output.get(),
                              p.debug_layer0_mlp_output.bytes(), cudaMemcpyDeviceToDevice, stream_),
                          "capture suffix layer-0 MLP output debug stage");
            }
            if (public_fp32_) {
                CheckCuda(
                    PublicSuffixPostFeedForwardNorm(
                        p.suffix_mlp_output.get(), p.suffix_residual.get(),
                        reinterpret_cast<const void*>(mlp_modulation + 2U * kActionHidden * 2U),
                        post_feedforward.data, suffix_next->get(), suffix_length_, stream_),
                    "public suffix post-FFN norm/residual");
            } else {
                CheckDriver(suffix_kernels_->post_ffn_norm_residual(
                                driver_stream, p.suffix_mlp_output.driver(),
                                p.suffix_residual.driver(),
                                mlp_modulation + 2U * kActionHidden * 2U,
                                reinterpret_cast<CUdeviceptr>(post_feedforward.data),
                                suffix_next->driver()),
                            "suffix post-FFN norm/residual");
            }
            if (capture_debug_stages) {
                CheckCuda(cudaMemcpyAsync(static_cast<std::uint16_t*>(p.debug_suffix_stages.get()) +
                                              (layer + 1U) * suffix_hidden_elements_,
                                          suffix_next->get(),
                                          suffix_hidden_elements_ * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToDevice, stream_),
                          "capture suffix post-FFN debug stage");
            }
            std::swap(suffix_current, suffix_next);
        }
        const CUdeviceptr final_modulation = Bf16Offset(final_modulations_, step * kModulation);
        if (public_fp32_) {
            CheckCuda(PublicSuffixAdaptiveNorm(
                          suffix_current->get(), reinterpret_cast<const void*>(final_modulation),
                          p.suffix_final_hidden.get(), suffix_length_, stream_),
                      "public suffix final AdaRMSNorm");
        } else {
            CheckDriver(suffix_kernels_->final_adarmsnorm(driver_stream, suffix_current->driver(),
                                                          final_modulation,
                                                          p.suffix_final_hidden.driver()),
                        "suffix final AdaRMSNorm");
        }
        if (capture_debug_stages) {
            CheckCuda(cudaMemcpyAsync(p.debug_suffix_final_hidden.get(),
                                      p.suffix_final_hidden.get(),
                                      suffix_hidden_elements_ * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToDevice, stream_),
                      "capture suffix final hidden debug stage");
        }
        if (public_fp32_) {
            CheckCuda(PublicBf16ToFp32(p.suffix_final_hidden.get(),
                                       p.public_suffix_final_fp32.get(), suffix_hidden_elements_,
                                       stream_),
                      "public final hidden BF16-to-FP32");
            if (!public_action_output_plan_->Run(*cublas_, p.public_suffix_final_fp32.get(),
                                                 public_action_output_weight_.get(),
                                                 p.public_velocity_fp32.get(), stream_, &error)) {
                throw std::runtime_error(error);
            }
            CheckCuda(PublicSnapflowUpdateFp32(p.public_velocity_fp32.get(), action_current->get(),
                                               p.action_mask.get(), p.public_action_fp32.get(),
                                               action_elements_, kActionDimension,
                                               snapflow_velocity_clip_, stream_),
                      "public FP32 SnapFlow clamp/update");
            if (capture_debug_stages) {
                CheckCuda(cudaMemcpyAsync(p.debug_linear_update.get(), p.public_velocity_fp32.get(),
                                          p.debug_linear_update.bytes(), cudaMemcpyDeviceToDevice,
                                          stream_),
                          "capture public FP32 velocity");
                CheckCuda(cudaMemcpyAsync(p.debug_action.get(), p.public_action_fp32.get(),
                                          p.debug_action.bytes(), cudaMemcpyDeviceToDevice,
                                          stream_),
                          "capture public FP32 normalized action");
            }
            break; // The public package contract requires exactly one iteration.
        } else if (snapflow_) {
            if (!suffix_action_output_bias_plan_->Run(*cublas_, p.suffix_final_hidden.get(),
                                                      action_output_weight.data,
                                                      p.linear_update.get(), stream_, &error)) {
                throw std::runtime_error(error);
            }
            if (capture_debug_stages) {
                CheckCuda(cudaMemcpyAsync(p.debug_linear_update.get(), p.linear_update.get(),
                                          action_elements_ * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToDevice, stream_),
                          "capture linear update debug stage");
            }
            CheckDriver(suffix_kernels_->action_snapflow_update(
                            driver_stream, p.linear_update.driver(), snapflow_zero_bias_.driver(),
                            action_current->driver(), p.action_mask.driver(),
                            action_next->driver()),
                        "SnapFlow velocity clamp/update");
        } else {
            if (!suffix_action_output_plan_->RunScaled(
                    *cublas_, p.suffix_final_hidden.get(), action_output_weight.data,
                    action_current->get(), p.linear_update.get(), -0.1F, 1.0F, stream_, &error)) {
                throw std::runtime_error(error);
            }
            if (capture_debug_stages) {
                CheckCuda(cudaMemcpyAsync(p.debug_linear_update.get(), p.linear_update.get(),
                                          action_elements_ * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToDevice, stream_),
                          "capture linear update debug stage");
            }
            CheckDriver(suffix_kernels_->action_euler_bias_mask(
                            driver_stream, p.linear_update.driver(),
                            reinterpret_cast<CUdeviceptr>(action_output_bias.data),
                            p.action_mask.driver(), action_next->driver()),
                        "action Euler bias/mask");
        }
        std::swap(action_current, action_next);
    }
    if (public_fp32_)
        return diffusion_steps_;
    if (action_current != &p.action_a) {
        CheckCuda(cudaMemcpyAsync(p.action_a.get(), action_current->get(),
                                  action_elements_ * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToDevice, stream_),
                  "stabilize final action output buffer");
    }
    if (debug_dump_directory_.has_value()) {
        CheckCuda(cudaMemcpyAsync(p.debug_action.get(), p.action_a.get(),
                                  action_elements_ * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToDevice, stream_),
                  "capture final action debug stage");
    }
    return diffusion_steps_;
}

std::size_t RuntimeImpl::RunModel(GraphProfile& profile) {
    RunPrefix(profile);
    return RunSuffix(profile);
}

void RuntimeImpl::MaybeDumpDebugOutputs(const GraphProfile& profile) {
    if (debug_dump_completed_) {
        return;
    }
    if (!debug_dump_directory_.has_value()) {
        return;
    }
    const auto& directory = *debug_dump_directory_;
    debug_dump::RequireExistingDirectory(directory);

    std::vector<std::filesystem::path> targets;
    targets.reserve(3U * kLayers + 40U);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        targets.push_back(directory / ("prefix_key_" + std::to_string(layer) + ".bf16"));
        targets.push_back(directory / ("prefix_value_" + std::to_string(layer) + ".bf16"));
    }
    targets.push_back(directory / "suffix_layer_-1.bf16");
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        targets.push_back(directory / ("suffix_layer_" + std::to_string(layer) + ".bf16"));
    }
    targets.push_back(directory / "suffix_final_hidden.bf16");
    targets.push_back(directory / (public_fp32_ ? "linear_update.f32" : "linear_update.bf16"));
    targets.push_back(directory / (public_fp32_ ? "action_a.f32" : "action_a.bf16"));
    targets.push_back(directory / "input_modulations.bf16");
    targets.push_back(directory / "mlp_modulations.bf16");
    targets.push_back(directory / "final_modulation.bf16");
    const std::size_t layer0_internal_target_offset = targets.size();
    targets.push_back(directory / "suffix_layer_0_prenorm.bf16");
    targets.push_back(directory / "suffix_layer_0_qkv.bf16");
    targets.push_back(directory / "suffix_layer_0_query.bf16");
    targets.push_back(directory / "suffix_layer_0_key.bf16");
    targets.push_back(directory / "suffix_layer_0_value.bf16");
    targets.push_back(directory / "suffix_layer_0_logits.f32");
    targets.push_back(directory / "suffix_layer_0_probabilities.bf16");
    targets.push_back(directory / "suffix_layer_0_attention.bf16");
    targets.push_back(directory / "suffix_layer_0_attention_projection.bf16");
    targets.push_back(directory / "suffix_layer_0_post_attention_residual.bf16");
    targets.push_back(directory / "suffix_layer_0_mlp_input.bf16");
    targets.push_back(directory / "suffix_layer_0_mlp_hidden.bf16");
    targets.push_back(directory / "suffix_layer_0_mlp_output.bf16");
    const std::size_t prefix_layer0_target_offset = targets.size();
    targets.push_back(directory / "prefix_layer_0_input.bf16");
    targets.push_back(directory / "prefix_layer_0_prenorm.bf16");
    targets.push_back(directory / "prefix_layer_0_qkv.bf16");
    targets.push_back(directory / "prefix_layer_0_query.bf16");
    targets.push_back(directory / "prefix_layer_0_key.bf16");
    targets.push_back(directory / "prefix_layer_0_value.bf16");
    targets.push_back(directory / "prefix_layer_0_attention.bf16");
    targets.push_back(directory / "prefix_layer_0_attention_projection.bf16");
    targets.push_back(directory / "prefix_layer_0_post_attention_residual.bf16");
    targets.push_back(directory / "prefix_layer_0_mlp_input.bf16");
    targets.push_back(directory / "prefix_layer_0_mlp_output.bf16");
    targets.push_back(directory / "prefix_layer_0_hidden_output.bf16");
    const auto attention_metadata_target = targets.size();
    if (public_fp32_)
        targets.push_back(directory / "attention_output.json");
    targets.push_back(directory / "action_output.json");
    debug_dump::RequireTargetsAbsent(targets);

    const std::size_t cache_elements = kKeyValueHeads * profile.bucket * kHeadDimension;
    std::vector<std::uint16_t> host_cache(cache_elements);
    const auto* keys = static_cast<const std::uint16_t*>(profile.prefix_keys.get());
    const auto* values = static_cast<const std::uint16_t*>(profile.prefix_values.get());
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        CheckCuda(cudaMemcpy(host_cache.data(), keys + layer * cache_elements,
                             host_cache.size() * sizeof(host_cache[0]), cudaMemcpyDeviceToHost),
                  "download Prefix key debug dump");
        debug_dump::WriteExclusive(targets[2U * layer], host_cache.data(),
                                   host_cache.size() * sizeof(host_cache[0]));
        CheckCuda(cudaMemcpy(host_cache.data(), values + layer * cache_elements,
                             host_cache.size() * sizeof(host_cache[0]), cudaMemcpyDeviceToHost),
                  "download Prefix value debug dump");
        debug_dump::WriteExclusive(targets[2U * layer + 1U], host_cache.data(),
                                   host_cache.size() * sizeof(host_cache[0]));
    }

    const std::size_t suffix_target_offset = 2U * kLayers;
    std::vector<std::uint16_t> host_suffix_stages((kLayers + 1U) * suffix_hidden_elements_);
    CheckCuda(cudaMemcpy(host_suffix_stages.data(), profile.debug_suffix_stages.get(),
                         host_suffix_stages.size() * sizeof(host_suffix_stages[0]),
                         cudaMemcpyDeviceToHost),
              "download suffix debug stages");
    for (std::size_t stage = 0; stage < kLayers + 1U; ++stage) {
        debug_dump::WriteExclusive(targets[suffix_target_offset + stage],
                                   host_suffix_stages.data() + stage * suffix_hidden_elements_,
                                   suffix_hidden_elements_ * sizeof(host_suffix_stages[0]));
    }

    const std::size_t final_hidden_target = suffix_target_offset + kLayers + 1U;
    std::vector<std::uint16_t> host_final_hidden(suffix_hidden_elements_);
    CheckCuda(cudaMemcpy(host_final_hidden.data(), profile.debug_suffix_final_hidden.get(),
                         host_final_hidden.size() * sizeof(host_final_hidden[0]),
                         cudaMemcpyDeviceToHost),
              "download suffix final hidden debug stage");
    debug_dump::WriteExclusive(targets[final_hidden_target], host_final_hidden.data(),
                               host_final_hidden.size() * sizeof(host_final_hidden[0]));

    const std::size_t linear_update_target = final_hidden_target + 1U;
    std::vector<std::uint8_t> host_linear_update(profile.debug_linear_update.bytes());
    CheckCuda(cudaMemcpy(host_linear_update.data(), profile.debug_linear_update.get(),
                         host_linear_update.size() * sizeof(host_linear_update[0]),
                         cudaMemcpyDeviceToHost),
              "download linear update debug stage");
    debug_dump::WriteExclusive(targets[linear_update_target], host_linear_update.data(),
                               host_linear_update.size() * sizeof(host_linear_update[0]));

    const std::size_t action_target = linear_update_target + 1U;
    std::vector<std::uint8_t> host_action(profile.debug_action.bytes());
    CheckCuda(cudaMemcpy(host_action.data(), profile.debug_action.get(),
                         host_action.size() * sizeof(host_action[0]), cudaMemcpyDeviceToHost),
              "download action_a debug dump");
    debug_dump::WriteExclusive(targets[action_target], host_action.data(),
                               host_action.size() * sizeof(host_action[0]));

    const std::size_t selected_step = diffusion_steps_ - 1U;
    std::vector<std::uint16_t> host_layer_modulations(kLayers * kModulation);
    auto download_layer_modulations = [&](const DeviceBuffer& source, std::string_view label) {
        const auto* device = static_cast<const std::uint16_t*>(source.get());
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const std::size_t source_offset =
                (layer * kDiffusionSteps + selected_step) * kModulation;
            CheckCuda(cudaMemcpy(host_layer_modulations.data() + layer * kModulation,
                                 device + source_offset,
                                 kModulation * sizeof(host_layer_modulations[0]),
                                 cudaMemcpyDeviceToHost),
                      label);
        }
    };

    const std::size_t input_modulations_target = action_target + 1U;
    download_layer_modulations(input_modulations_, "download input modulation debug dump");
    debug_dump::WriteExclusive(targets[input_modulations_target], host_layer_modulations.data(),
                               host_layer_modulations.size() * sizeof(host_layer_modulations[0]));

    const std::size_t mlp_modulations_target = input_modulations_target + 1U;
    download_layer_modulations(mlp_modulations_, "download MLP modulation debug dump");
    debug_dump::WriteExclusive(targets[mlp_modulations_target], host_layer_modulations.data(),
                               host_layer_modulations.size() * sizeof(host_layer_modulations[0]));

    const std::size_t final_modulation_target = mlp_modulations_target + 1U;
    std::array<std::uint16_t, kModulation> host_final_modulation{};
    const auto* final_modulations = static_cast<const std::uint16_t*>(final_modulations_.get());
    CheckCuda(cudaMemcpy(host_final_modulation.data(),
                         final_modulations + selected_step * kModulation,
                         host_final_modulation.size() * sizeof(host_final_modulation[0]),
                         cudaMemcpyDeviceToHost),
              "download final modulation debug dump");
    debug_dump::WriteExclusive(targets[final_modulation_target], host_final_modulation.data(),
                               host_final_modulation.size() * sizeof(host_final_modulation[0]));

    // The quantized backend has different internal dtypes and fused boundaries.
    // Only the shared cache/layer/modulation outputs above are valid for it.
    if (thor_fp8_) {
        debug_dump_completed_ = true;
        return;
    }
    auto write_device_debug = [&](std::size_t target_index, const DeviceBuffer& source,
                                  std::string_view label) {
        std::vector<unsigned char> host(source.bytes());
        CheckCuda(cudaMemcpy(host.data(), source.get(), host.size(), cudaMemcpyDeviceToHost),
                  label);
        debug_dump::WriteExclusive(targets[target_index], host.data(), host.size());
    };
    std::size_t layer0_target = layer0_internal_target_offset;
    write_device_debug(layer0_target++, profile.debug_layer0_prenorm,
                       "download suffix layer-0 prenorm debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_qkv,
                       "download suffix layer-0 QKV debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_query,
                       "download suffix layer-0 query debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_key,
                       "download suffix layer-0 key debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_value,
                       "download suffix layer-0 value debug stage");
    if (public_fp32_) {
        // These filenames remain in RequireTargetsAbsent: a stale AOT dump must
        // be rejected, even though fused attention does not materialize them.
        layer0_target += 2U;
    } else {
        write_device_debug(layer0_target++, profile.debug_layer0_logits,
                           "download suffix layer-0 logits debug stage");
        write_device_debug(layer0_target++, profile.debug_layer0_probabilities,
                           "download suffix layer-0 probabilities debug stage");
    }
    write_device_debug(layer0_target++, profile.debug_layer0_attention,
                       "download suffix layer-0 attention debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_attention_projection,
                       "download suffix layer-0 attention projection debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_post_attention_residual,
                       "download suffix layer-0 post-attention residual debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_mlp_input,
                       "download suffix layer-0 MLP input debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_mlp_hidden,
                       "download suffix layer-0 MLP hidden debug stage");
    write_device_debug(layer0_target++, profile.debug_layer0_mlp_output,
                       "download suffix layer-0 MLP output debug stage");
    std::size_t prefix_layer0_target = prefix_layer0_target_offset;
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_input,
                       "download Prefix layer-0 input debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_prenorm,
                       "download Prefix layer-0 prenorm debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_qkv,
                       "download Prefix layer-0 QKV debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_query,
                       "download Prefix layer-0 query debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_key,
                       "download Prefix layer-0 key debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_value,
                       "download Prefix layer-0 value debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_attention,
                       "download Prefix layer-0 attention debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_attention_projection,
                       "download Prefix layer-0 attention projection debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_post_attention_residual,
                       "download Prefix layer-0 post-attention residual debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_mlp_input,
                       "download Prefix layer-0 MLP input debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_mlp_output,
                       "download Prefix layer-0 MLP output debug stage");
    write_device_debug(prefix_layer0_target++, profile.debug_prefix_layer0_hidden_output,
                       "download Prefix layer-0 hidden output debug stage");
    if (public_fp32_) {
        std::ostringstream attention_metadata;
        attention_metadata
            << "{\"schema_version\":1,\"kind\":\"dm05_native_attention_dump\","
            << "\"backend\":\"public_cutlass_mem_efficient\","
            << "\"prefix_length\":" << profile.actual_prefix_len << ","
            << "\"bucket\":" << profile.bucket << ","
            << "\"attention\":{\"file\":\"suffix_layer_0_attention.bf16\","
            << "\"dtype\":\"bfloat16\",\"shape\":[1," << suffix_length_ << ",8,256],"
            << "\"bytes\":" << profile.debug_layer0_attention.bytes() << "},"
            << "\"omitted\":[\"suffix_layer_0_logits.f32\",\"suffix_layer_0_probabilities.bf16\"],"
            << "\"omission_reason\":\"not_materialized_by_fused_attention\"}\n";
        const auto attention_text = attention_metadata.str();
        debug_dump::WriteExclusive(targets[attention_metadata_target], attention_text.data(),
                                   attention_text.size());
    }
    const char* action_dtype = public_fp32_ ? "float32" : "bfloat16";
    const char* action_file = public_fp32_ ? "action_a.f32" : "action_a.bf16";
    const char* update_file = public_fp32_ ? "linear_update.f32" : "linear_update.bf16";
    const char* sampling =
        public_fp32_ ? "public_snapflow1_fp32" : (snapflow_ ? "snapflow1" : "legacy_euler");
    std::ostringstream metadata;
    metadata << "{\"schema_version\":1,\"kind\":\"dm05_native_action_dump\","
             << "\"native_abi_version\":" << DM05_RUNTIME_ABI_VERSION << ",\"sampling_mode\":\""
             << sampling << "\","
             << "\"actions\":{\"file\":\"" << action_file << "\",\"dtype\":\"" << action_dtype
             << "\",\"shape\":[1," << suffix_length_
             << ",32],\"bytes\":" << profile.debug_action.bytes() << "},"
             << "\"linear_update\":{\"file\":\"" << update_file << "\",\"dtype\":\"" << action_dtype
             << "\",\"shape\":[1," << suffix_length_
             << ",32],\"bytes\":" << profile.debug_linear_update.bytes() << "},"
             << "\"linear_update_semantics\":\""
             << (snapflow_ ? "velocity_before_clamp"
                           : "euler_scaled_gemm_plus_noise_before_bias_mask")
             << "\"}\n";
    const auto text = metadata.str();
    debug_dump::WriteExclusive(targets.back(), text.data(), text.size());
    debug_dump_completed_ = true;
}

GraphProfile& RuntimeImpl::SelectProfile(std::size_t request_length) {
    const auto found = std::lower_bound(buckets_.begin(), buckets_.end(), request_length);
    if (found == buckets_.end()) {
        throw std::invalid_argument("Prefix length exceeds largest static bucket");
    }
    return *profiles_[static_cast<std::size_t>(found - buckets_.begin())];
}

void RuntimeImpl::Infer(const Dm05InferRequest& request, Dm05InferResponse* response) {
    if (response == nullptr || response->actions == nullptr) {
        throw std::invalid_argument("inference response is null");
    }
    if (response->actions_capacity < action_elements_) {
        throw std::invalid_argument(
            "inference response capacity is below configured chunk_size * 32");
    }
    std::lock_guard<std::mutex> lock(inference_mutex_);
    CheckCuda(cudaSetDevice(device_), "cudaSetDevice for inference");
    RequireDm05KernelContext();
    GraphProfile& profile = SelectProfile(request.prefix_len);
    const auto start = std::chrono::steady_clock::now();
    const double host_prepare_latency_ms = UploadRequest(profile, request);
    CapturedGraph& captured =
        public_fp32_ ? PublicGraph(profile, request.prefix_len) : *profile.captured_graph;
    CheckCuda(cudaGraphLaunch(captured.graph_exec, stream_), "replay DM05 CUDA Graph");
    CheckCuda(cudaEventRecord(graph_end_.get(), stream_), "record graph end");
    std::vector<std::uint16_t> output(public_fp32_ ? 0 : action_elements_);
    if (public_fp32_) {
        CheckCuda(cudaMemcpyAsync(response->actions, profile.public_action_fp32.get(),
                                  action_elements_ * sizeof(float), cudaMemcpyDeviceToHost,
                                  stream_),
                  "download public FP32 DM05 actions");
    } else {
        CheckCuda(cudaMemcpyAsync(output.data(), profile.action_a.get(),
                                  output.size() * sizeof(output[0]), cudaMemcpyDeviceToHost,
                                  stream_),
                  "download DM05 BF16 actions");
    }
    CheckCuda(cudaEventRecord(output_copy_end_.get(), stream_), "record output-copy end");
    CheckCuda(cudaStreamSynchronize(stream_), "complete DM05 inference");
    MaybeDumpDebugOutputs(profile);
    const auto finish = std::chrono::steady_clock::now();
    for (std::size_t index = 0; index < output.size(); ++index) {
        response->actions[index] = Bfloat16ToFloat(output[index]);
    }
    if (public_fp32_ && !std::all_of(response->actions, response->actions + action_elements_,
                                     [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("public SnapFlow produced a nonfinite velocity/action");
    }
    response->actions_len = action_elements_;
    response->prefix_bucket = profile.bucket;
    response->cuda_graph_nodes = captured.cuda_graph_nodes;
    ++policy_calls_;
    cumulative_suffix_iterations_ += captured.suffix_iterations_per_replay;
    response->suffix_iterations = captured.suffix_iterations_per_replay;
    response->suffix_layer_executions = captured.suffix_iterations_per_replay * kLayers;
    response->policy_call_index = policy_calls_;
    response->cumulative_suffix_iterations = cumulative_suffix_iterations_;
    response->model_latency_ms = std::chrono::duration<double, std::milli>(finish - start).count();
    response->host_prepare_latency_ms = host_prepare_latency_ms;
    response->input_upload_gpu_ms =
        ElapsedMilliseconds(input_upload_start_, vision_start_, "measure input upload");
    response->vision_gpu_ms = ElapsedMilliseconds(vision_start_, vision_end_, "measure vision");
    response->graph_gpu_ms = ElapsedMilliseconds(vision_end_, graph_end_, "measure graph");
    response->output_copy_gpu_ms =
        ElapsedMilliseconds(graph_end_, output_copy_end_, "measure output copy");
    if (public_fp32_ && PublicGraphLogging()) {
        std::fprintf(
            stderr,
            "DM05 public policy completed index=%llu logical_suffix_iterations=%zu cache_entries=%zu\n",
            static_cast<unsigned long long>(policy_calls_), captured.suffix_iterations_per_replay,
            public_graphs_.size());
    }
}

void CopyError(const std::string& message, char* error, std::size_t error_capacity) {
    if (error == nullptr || error_capacity == 0) {
        return;
    }
    const std::size_t bytes = std::min(error_capacity - 1, message.size());
    std::memcpy(error, message.data(), bytes);
    error[bytes] = '\0';
}

} // namespace
} // namespace dm05

struct Dm05Runtime {
    std::unique_ptr<dm05::RuntimeImpl> implementation;
};

extern "C" uint32_t dm05_runtime_abi_version(void) {
    return DM05_RUNTIME_ABI_VERSION;
}

extern "C" const char* dm05_runtime_tensorrt_version(void) {
    static const std::string version =
        std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
        std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD);
    if (getInferLibVersion() !=
        NV_TENSORRT_MAJOR * 10000 + NV_TENSORRT_MINOR * 100 + NV_TENSORRT_PATCH) {
        return "header/library version mismatch";
    }
    return version.c_str();
}

extern "C" int dm05_runtime_cuda_version(void) {
    int version = 0;
    return cudaRuntimeGetVersion(&version) == cudaSuccess ? version : 0;
}

extern "C" int dm05_runtime_create(const Dm05RuntimeConfig* config, Dm05Runtime** runtime,
                                   char* error, size_t error_capacity) {
    if (runtime != nullptr) {
        *runtime = nullptr;
    }
    try {
        if (config == nullptr || runtime == nullptr) {
            throw std::invalid_argument("runtime config/output pointer is null");
        }
        auto value = std::make_unique<Dm05Runtime>();
        value->implementation = std::make_unique<dm05::RuntimeImpl>(*config);
        *runtime = value.release();
        return 0;
    } catch (const std::exception& exception) {
        dm05::CopyError(exception.what(), error, error_capacity);
        return 1;
    }
}

extern "C" int dm05_runtime_infer(Dm05Runtime* runtime, const Dm05InferRequest* request,
                                  Dm05InferResponse* response, char* error, size_t error_capacity) {
    try {
        if (runtime == nullptr || runtime->implementation == nullptr || request == nullptr) {
            throw std::invalid_argument("runtime/request pointer is null");
        }
        runtime->implementation->Infer(*request, response);
        return 0;
    } catch (const std::exception& exception) {
        dm05::CopyError(exception.what(), error, error_capacity);
        return 1;
    }
}

extern "C" const char* dm05_runtime_device_name(const Dm05Runtime* runtime) {
    if (runtime == nullptr || runtime->implementation == nullptr) {
        return nullptr;
    }
    return runtime->implementation->device_name().c_str();
}

extern "C" const char* dm05_runtime_device_uuid(const Dm05Runtime* runtime) {
    if (runtime == nullptr || runtime->implementation == nullptr) {
        return nullptr;
    }
    return runtime->implementation->device_uuid().c_str();
}

extern "C" void dm05_runtime_destroy(Dm05Runtime* runtime) {
    delete runtime;
}

#include "dm05_cublaslt.h"
#include "dm05_device_weights.h"
#include "dm05_weight_pack.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
#include "dm05_action_euler_bias_mask_linked.h"
#include "dm05_action_input_bias_linked.h"
#include "dm05_suffix_attn_postnorm_residual_prenorm_linked.h"
#include "dm05_suffix_attn_value_b704_linked.h"
#include "dm05_suffix_final_adarmsnorm_linked.h"
#include "dm05_suffix_geglu_gate_up_linked.h"
#include "dm05_suffix_input_adarmsnorm_linked.h"
#include "dm05_suffix_mlp_down_linked.h"
#include "dm05_suffix_post_ffn_norm_residual_linked.h"
#include "dm05_suffix_qk_logits_b704_linked.h"
#include "dm05_suffix_qkv_qknorm_rope_linked.h"
#include "dm05_suffix_softmax_b704_linked.h"
}

namespace {

constexpr std::size_t kBucket = 704;
constexpr std::size_t kSuffixLength = 10;
constexpr std::size_t kActionDimension = 32;
constexpr std::size_t kHidden = 1024;
constexpr std::size_t kQkvHidden = 4096;
constexpr std::size_t kAttentionHidden = 2048;
constexpr std::size_t kIntermediate = 4096;
constexpr std::size_t kHeadDimension = 256;
constexpr std::size_t kQueryHeads = 8;
constexpr std::size_t kKeyValueHeads = 4;
constexpr std::size_t kLayers = 34;
constexpr std::size_t kDiffusionSteps = 10;
constexpr std::size_t kModulation = 3 * kHidden;
constexpr std::size_t kTotalKv = kBucket + kSuffixLength;

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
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
    throw std::runtime_error(std::string(operation) + ": " + (name == nullptr ? "unknown" : name) +
                             " (" + (message == nullptr ? "no message" : message) + ")");
}

template <typename T> std::vector<T> ReadFile(const std::string& path, std::size_t elements) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    const auto bytes = static_cast<std::size_t>(stream.tellg());
    if (bytes != elements * sizeof(T)) {
        throw std::runtime_error("unexpected byte length for " + path + ": " +
                                 std::to_string(bytes));
    }
    stream.seekg(0);
    std::vector<T> output(elements);
    stream.read(reinterpret_cast<char*>(output.data()), static_cast<std::streamsize>(bytes));
    if (!stream) {
        throw std::runtime_error("cannot read " + path);
    }
    return output;
}

class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
        CheckCuda(cudaMalloc(&pointer_, bytes), "cudaMalloc");
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            static_cast<void>(cudaFree(pointer_));
        }
    }

    void* get() const {
        return pointer_;
    }
    std::size_t bytes() const {
        return bytes_;
    }
    CUdeviceptr driver() const {
        return reinterpret_cast<CUdeviceptr>(pointer_);
    }

  private:
    void* pointer_ = nullptr;
    std::size_t bytes_ = 0;
};

template <typename T>
void Upload(const std::vector<T>& source, DeviceBuffer& destination, cudaStream_t stream) {
    if (source.size() * sizeof(T) > destination.bytes()) {
        throw std::runtime_error("upload exceeds device buffer");
    }
    CheckCuda(cudaMemcpyAsync(destination.get(), source.data(), source.size() * sizeof(T),
                              cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync host-to-device");
}

float Bfloat16ToFloat(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

struct ErrorStats {
    float max_absolute = 0.0F;
    double mean_absolute = 0.0;
};

ErrorStats CompareBfloat16(const void* actual_device, const std::string& expected_path,
                           std::size_t elements) {
    const auto expected = ReadFile<std::uint16_t>(expected_path, elements);
    std::vector<std::uint16_t> actual(elements);
    CheckCuda(cudaMemcpy(actual.data(), actual_device, elements * sizeof(actual[0]),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy device-to-host");
    ErrorStats stats;
    double total = 0.0;
    for (std::size_t index = 0; index < elements; ++index) {
        const float actual_value = Bfloat16ToFloat(actual[index]);
        const float expected_value = Bfloat16ToFloat(expected[index]);
        if (!std::isfinite(actual_value) || !std::isfinite(expected_value)) {
            throw std::runtime_error("non-finite value during suffix comparison");
        }
        const float error = std::abs(actual_value - expected_value);
        stats.max_absolute = std::max(stats.max_absolute, error);
        total += error;
    }
    stats.mean_absolute = total / static_cast<double>(elements);
    return stats;
}

void PrintParity(std::string_view label, const void* actual_device,
                 const std::string& expected_path, std::size_t elements) {
    const auto error = CompareBfloat16(actual_device, expected_path, elements);
    std::cout << label << ": max=" << error.max_absolute << ", mean=" << error.mean_absolute
              << '\n';
}

void PrintFloatParity(std::string_view label, const void* actual_device,
                      const std::string& expected_path, std::size_t elements) {
    const auto expected = ReadFile<float>(expected_path, elements);
    std::vector<float> actual(elements);
    CheckCuda(cudaMemcpy(actual.data(), actual_device, elements * sizeof(actual[0]),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy float device-to-host");
    float maximum = 0.0F;
    double total = 0.0;
    std::size_t sentinel_mismatches = 0;
    std::vector<std::size_t> first_sentinel_mismatches;
    for (std::size_t index = 0; index < elements; ++index) {
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index])) {
            throw std::runtime_error("non-finite value during float comparison");
        }
        const float error = std::abs(actual[index] - expected[index]);
        maximum = std::max(maximum, error);
        total += error;
        const bool actual_sentinel = actual[index] < -1.0e30F;
        const bool expected_sentinel = expected[index] < -1.0e30F;
        if (actual_sentinel != expected_sentinel) {
            ++sentinel_mismatches;
            if (first_sentinel_mismatches.size() < 8) {
                first_sentinel_mismatches.push_back(index);
            }
        }
    }
    std::cout << label << ": max=" << maximum << ", mean=" << total / static_cast<double>(elements)
              << ", sentinel_mismatches=" << sentinel_mismatches << '\n';
    for (const std::size_t index : first_sentinel_mismatches) {
        const std::size_t key = index % kTotalKv;
        const std::size_t query = (index / kTotalKv) % kSuffixLength;
        const std::size_t head = index / (kTotalKv * kSuffixLength);
        std::cout << "  sentinel mismatch h=" << head << " q=" << query << " k=" << key
                  << " actual=" << actual[index] << " expected=" << expected[index] << '\n';
    }
}

const dm05::DeviceTensorView& RequireWeight(const dm05::DeviceWeightPack& pack,
                                            const std::string& name) {
    const auto* tensor = pack.Find(name);
    if (tensor == nullptr) {
        throw std::runtime_error("missing device weight: " + name);
    }
    return *tensor;
}

CUdeviceptr Bf16Offset(const DeviceBuffer& buffer, std::size_t elements) {
    return buffer.driver() + elements * sizeof(std::uint16_t);
}

void LoadKernels() {
    load_dm05_action_input_bias();
    load_dm05_action_euler_bias_mask();
    load_dm05_suffix_input_adarmsnorm();
    load_dm05_suffix_qkv_qknorm_rope();
    load_dm05_suffix_qk_logits_b704();
    load_dm05_suffix_softmax_b704();
    load_dm05_suffix_attn_value_b704();
    load_dm05_suffix_attn_postnorm_residual_prenorm();
    load_dm05_suffix_geglu_gate_up();
    load_dm05_suffix_mlp_down();
    load_dm05_suffix_post_ffn_norm_residual();
    load_dm05_suffix_final_adarmsnorm();
}

void UnloadKernels() {
    unload_dm05_suffix_final_adarmsnorm();
    unload_dm05_suffix_post_ffn_norm_residual();
    unload_dm05_suffix_mlp_down();
    unload_dm05_suffix_geglu_gate_up();
    unload_dm05_suffix_attn_postnorm_residual_prenorm();
    unload_dm05_suffix_attn_value_b704();
    unload_dm05_suffix_softmax_b704();
    unload_dm05_suffix_qk_logits_b704();
    unload_dm05_suffix_qkv_qknorm_rope();
    unload_dm05_suffix_input_adarmsnorm();
    unload_dm05_action_euler_bias_mask();
    unload_dm05_action_input_bias();
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3 && argc != 4) {
            std::cerr << "usage: " << argv[0]
                      << " WEIGHT_PACK END_TO_END_GOLDEN [PREFIX_CACHE_DIR]\n";
            return 2;
        }
        const std::string weight_path = argv[1];
        const std::string golden_root = argv[2];
        const std::string prefix_cache_root = argc == 4 ? argv[3] : golden_root;

        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        CheckCuda(cudaFree(nullptr), "initialize CUDA context");
        cudaStream_t stream = nullptr;
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        const CUstream driver_stream = reinterpret_cast<CUstream>(stream);

        std::string error;
        auto host_weights = dm05::WeightPack::Open(weight_path, &error);
        if (host_weights == nullptr) {
            throw std::runtime_error(error);
        }
        auto weights = dm05::DeviceWeightPack::Upload(*host_weights, stream, &error);
        if (weights == nullptr) {
            throw std::runtime_error(error);
        }
        auto cublas = dm05::CublasLtContext::Create(64ULL << 20U, &error);
        if (cublas == nullptr) {
            throw std::runtime_error(error);
        }
        auto action_input_plan =
            dm05::Bf16GemmPlan::Create(*cublas, kSuffixLength, kHidden, kActionDimension, &error);
        auto qkv_plan =
            dm05::Bf16GemmPlan::Create(*cublas, kSuffixLength, kQkvHidden, kHidden, &error);
        auto output_plan =
            dm05::Bf16GemmPlan::Create(*cublas, kSuffixLength, kHidden, kAttentionHidden, &error);
        auto action_output_plan =
            dm05::Bf16GemmPlan::Create(*cublas, kSuffixLength, kActionDimension, kHidden, &error);
        if (action_input_plan == nullptr || qkv_plan == nullptr || output_plan == nullptr ||
            action_output_plan == nullptr) {
            throw std::runtime_error(error);
        }

        std::vector<std::unique_ptr<DeviceBuffer>> prefix_keys;
        std::vector<std::unique_ptr<DeviceBuffer>> prefix_values;
        prefix_keys.reserve(kLayers);
        prefix_values.reserve(kLayers);
        constexpr std::size_t kPrefixCacheElements = kKeyValueHeads * kBucket * kHeadDimension;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            auto key = std::make_unique<DeviceBuffer>(kPrefixCacheElements * sizeof(std::uint16_t));
            auto value =
                std::make_unique<DeviceBuffer>(kPrefixCacheElements * sizeof(std::uint16_t));
            Upload(ReadFile<std::uint16_t>(prefix_cache_root + "/prefix_key_" +
                                               std::to_string(layer) + ".bf16",
                                           kPrefixCacheElements),
                   *key, stream);
            Upload(ReadFile<std::uint16_t>(prefix_cache_root + "/prefix_value_" +
                                               std::to_string(layer) + ".bf16",
                                           kPrefixCacheElements),
                   *value, stream);
            prefix_keys.push_back(std::move(key));
            prefix_values.push_back(std::move(value));
        }

        DeviceBuffer prefix_visible(kBucket * sizeof(std::int8_t));
        const auto input_ids = ReadFile<std::int64_t>(golden_root + "/input_ids.i64", kBucket);
        const auto attention_mask =
            ReadFile<std::int64_t>(golden_root + "/attention_mask.i64", kBucket);
        std::vector<std::int8_t> visible(kBucket);
        for (std::size_t token = 0; token < kBucket; ++token) {
            visible[token] = attention_mask[token] != 0 && input_ids[token] != 0 ? 1 : 0;
        }
        Upload(visible, prefix_visible, stream);

        DeviceBuffer rope_cos_sliding(kSuffixLength * kHeadDimension * 2U);
        DeviceBuffer rope_sin_sliding(kSuffixLength * kHeadDimension * 2U);
        DeviceBuffer rope_cos_full(kSuffixLength * kHeadDimension * 2U);
        DeviceBuffer rope_sin_full(kSuffixLength * kHeadDimension * 2U);
        Upload(ReadFile<std::uint16_t>(golden_root + "/suffix_rope_cos_sliding_attention.bf16",
                                       kSuffixLength * kHeadDimension),
               rope_cos_sliding, stream);
        Upload(ReadFile<std::uint16_t>(golden_root + "/suffix_rope_sin_sliding_attention.bf16",
                                       kSuffixLength * kHeadDimension),
               rope_sin_sliding, stream);
        Upload(ReadFile<std::uint16_t>(golden_root + "/suffix_rope_cos_full_attention.bf16",
                                       kSuffixLength * kHeadDimension),
               rope_cos_full, stream);
        Upload(ReadFile<std::uint16_t>(golden_root + "/suffix_rope_sin_full_attention.bf16",
                                       kSuffixLength * kHeadDimension),
               rope_sin_full, stream);

        constexpr std::size_t kLayerModulationElements = kLayers * kDiffusionSteps * kModulation;
        DeviceBuffer input_modulations(kLayerModulationElements * 2U);
        DeviceBuffer mlp_modulations(kLayerModulationElements * 2U);
        DeviceBuffer final_modulations(kDiffusionSteps * kModulation * 2U);
        Upload(ReadFile<std::uint16_t>(golden_root + "/input_modulations.bf16",
                                       kLayerModulationElements),
               input_modulations, stream);
        Upload(ReadFile<std::uint16_t>(golden_root + "/mlp_modulations.bf16",
                                       kLayerModulationElements),
               mlp_modulations, stream);
        Upload(ReadFile<std::uint16_t>(golden_root + "/final_modulation.bf16",
                                       kDiffusionSteps * kModulation),
               final_modulations, stream);

        constexpr std::size_t kActionElements = kSuffixLength * kActionDimension;
        constexpr std::size_t kHiddenElements = kSuffixLength * kHidden;
        DeviceBuffer action_mask(kActionDimension * 2U);
        auto action_mask_host =
            ReadFile<std::uint16_t>(golden_root + "/action_mask.bf16", kActionDimension);
        Upload(action_mask_host, action_mask, stream);
        auto noise =
            ReadFile<std::uint16_t>(golden_root + "/diffusion_noise.bf16", kActionElements);
        for (std::size_t index = 0; index < kActionElements; ++index) {
            if (action_mask_host[index % kActionDimension] == 0U) {
                noise[index] = 0U;
            }
        }
        DeviceBuffer action_a(kActionElements * 2U);
        DeviceBuffer action_b(kActionElements * 2U);
        DeviceBuffer linear_update(kActionElements * 2U);
        Upload(noise, action_a, stream);

        DeviceBuffer suffix_a(kHiddenElements * 2U);
        DeviceBuffer suffix_b(kHiddenElements * 2U);
        DeviceBuffer prenorm(kHiddenElements * 2U);
        DeviceBuffer qkv(kSuffixLength * kQkvHidden * 2U);
        DeviceBuffer query(kQueryHeads * kSuffixLength * kHeadDimension * 2U);
        DeviceBuffer suffix_key(kKeyValueHeads * kSuffixLength * kHeadDimension * 2U);
        DeviceBuffer suffix_value(kKeyValueHeads * kSuffixLength * kHeadDimension * 2U);
        DeviceBuffer logits(kQueryHeads * kSuffixLength * kTotalKv * sizeof(float));
        DeviceBuffer probabilities(kQueryHeads * kSuffixLength * kTotalKv * 2U);
        DeviceBuffer attention(kSuffixLength * kAttentionHidden * 2U);
        DeviceBuffer residual(kHiddenElements * 2U);
        DeviceBuffer mlp_input(kHiddenElements * 2U);
        DeviceBuffer mlp_hidden(kSuffixLength * kIntermediate * 2U);
        DeviceBuffer mlp_output(kHiddenElements * 2U);
        DeviceBuffer final_hidden(kHiddenElements * 2U);

        const auto& action_input_weight = RequireWeight(*weights, "action.input.weight");
        const auto& action_input_bias = RequireWeight(*weights, "action.input.bias");
        const auto& action_output_weight = RequireWeight(*weights, "action.output.weight");
        const auto& action_output_bias = RequireWeight(*weights, "action.output.bias");

        LoadKernels();
        DeviceBuffer* action_current = &action_a;
        DeviceBuffer* action_next = &action_b;
        DeviceBuffer* suffix_current = &suffix_a;
        DeviceBuffer* suffix_next = &suffix_b;
        for (std::size_t step = 0; step < kDiffusionSteps; ++step) {
            if (!action_input_plan->Run(*cublas, action_current->get(), action_input_weight.data,
                                        suffix_current->get(), stream, &error)) {
                throw std::runtime_error(error);
            }
            CheckDriver(dm05_action_input_bias_default(
                            driver_stream, suffix_current->driver(),
                            reinterpret_cast<CUdeviceptr>(action_input_bias.data),
                            suffix_current->driver()),
                        "action input bias");
            if (step == 0) {
                PrintParity("step 0 action input parity", action_current->get(),
                            golden_root + "/suffix_step0_action_input.bf16", kActionElements);
                PrintParity("step 0 suffix embedding parity", suffix_current->get(),
                            golden_root + "/suffix_step0_suffix_embeddings.bf16", kHiddenElements);
            }

            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                const std::string prefix = "action.layers." + std::to_string(layer);
                const auto& qkv_weight = RequireWeight(*weights, prefix + ".attn.qkv.weight");
                const auto& q_norm = RequireWeight(*weights, prefix + ".attn.q_norm.weight");
                const auto& k_norm = RequireWeight(*weights, prefix + ".attn.k_norm.weight");
                const auto& output_weight = RequireWeight(*weights, prefix + ".attn.o.weight");
                const auto& post_attention =
                    RequireWeight(*weights, prefix + ".post_attention_norm.weight");
                const auto& gate_weight = RequireWeight(*weights, prefix + ".mlp.gate.weight");
                const auto& up_weight = RequireWeight(*weights, prefix + ".mlp.up.weight");
                const auto& down_weight = RequireWeight(*weights, prefix + ".mlp.down.weight");
                const auto& post_feedforward =
                    RequireWeight(*weights, prefix + ".post_feedforward_norm.weight");

                const std::size_t modulation_offset =
                    (layer * kDiffusionSteps + step) * kModulation;
                const CUdeviceptr input_modulation =
                    Bf16Offset(input_modulations, modulation_offset);
                const CUdeviceptr mlp_modulation = Bf16Offset(mlp_modulations, modulation_offset);
                CheckDriver(
                    dm05_suffix_input_adarmsnorm_default(driver_stream, suffix_current->driver(),
                                                         input_modulation, prenorm.driver()),
                    "suffix input AdaRMSNorm");
                if (step == 0 && layer == 0) {
                    PrintParity("layer 0 suffix prenorm parity", prenorm.get(),
                                golden_root + "/suffix_layer0_prenorm.bf16", kHiddenElements);
                }
                if (!qkv_plan->Run(*cublas, prenorm.get(), qkv_weight.data, qkv.get(), stream,
                                   &error)) {
                    throw std::runtime_error(error);
                }
                const bool full_attention = (layer + 1U) % 6U == 0U;
                const auto& cosine = full_attention ? rope_cos_full : rope_cos_sliding;
                const auto& sine = full_attention ? rope_sin_full : rope_sin_sliding;
                CheckDriver(
                    dm05_suffix_qkv_qknorm_rope_default(
                        driver_stream, qkv.driver(), reinterpret_cast<CUdeviceptr>(q_norm.data),
                        reinterpret_cast<CUdeviceptr>(k_norm.data), cosine.driver(), sine.driver(),
                        query.driver(), suffix_key.driver(), suffix_value.driver()),
                    "suffix QKV/QKNorm/RoPE");
                if (step == 0 && layer == 0) {
                    PrintParity("layer 0 suffix QKV parity", qkv.get(),
                                golden_root + "/suffix_layer0_qkv.bf16",
                                kSuffixLength * kQkvHidden);
                    PrintParity("layer 0 suffix query parity", query.get(),
                                golden_root + "/suffix_layer0_query.bf16",
                                kQueryHeads * kSuffixLength * kHeadDimension);
                    PrintParity("layer 0 suffix key parity", suffix_key.get(),
                                golden_root + "/suffix_layer0_key.bf16",
                                kKeyValueHeads * kSuffixLength * kHeadDimension);
                    PrintParity("layer 0 suffix value parity", suffix_value.get(),
                                golden_root + "/suffix_layer0_value.bf16",
                                kKeyValueHeads * kSuffixLength * kHeadDimension);
                }
                CheckDriver(dm05_suffix_qk_logits_b704_default(
                                driver_stream, query.driver(), prefix_keys[layer]->driver(),
                                suffix_key.driver(), prefix_visible.driver(), logits.driver()),
                            "suffix QK logits");
                CheckDriver(dm05_suffix_softmax_b704_default(driver_stream, logits.driver(),
                                                             probabilities.driver()),
                            "suffix softmax");
                CheckDriver(
                    dm05_suffix_attn_value_b704_default(driver_stream, probabilities.driver(),
                                                        prefix_values[layer]->driver(),
                                                        suffix_value.driver(), attention.driver()),
                    "suffix attention value");
                if (step == 0 && layer == 0) {
                    PrintFloatParity("layer 0 suffix logits parity", logits.get(),
                                     golden_root + "/suffix_layer0_logits.f32",
                                     kQueryHeads * kSuffixLength * kTotalKv);
                    PrintParity("layer 0 suffix probability parity", probabilities.get(),
                                golden_root + "/suffix_layer0_probabilities.bf16",
                                kQueryHeads * kSuffixLength * kTotalKv);
                    PrintParity("layer 0 suffix attention parity", attention.get(),
                                golden_root + "/suffix_layer0_attention.bf16",
                                kSuffixLength * kAttentionHidden);
                }
                if (!output_plan->Run(*cublas, attention.get(), output_weight.data, residual.get(),
                                      stream, &error)) {
                    throw std::runtime_error(error);
                }
                if (step == 0 && layer == 0) {
                    PrintParity("layer 0 suffix attention projection parity", residual.get(),
                                golden_root + "/suffix_layer0_attention_projection.bf16",
                                kHiddenElements);
                }
                CheckDriver(dm05_suffix_attn_postnorm_residual_prenorm_default(
                                driver_stream, residual.driver(), suffix_current->driver(),
                                input_modulation + 2U * kHidden * 2U,
                                reinterpret_cast<CUdeviceptr>(post_attention.data), mlp_modulation,
                                residual.driver(), mlp_input.driver()),
                            "suffix post-attention norms");
                if (step == 0 && layer == 0) {
                    PrintParity("layer 0 suffix residual parity", residual.get(),
                                golden_root + "/suffix_layer0_residual.bf16", kHiddenElements);
                    PrintParity("layer 0 suffix MLP input parity", mlp_input.get(),
                                golden_root + "/suffix_layer0_mlp_input.bf16", kHiddenElements);
                }
                CheckDriver(dm05_suffix_geglu_gate_up_default(
                                driver_stream, mlp_input.driver(),
                                reinterpret_cast<CUdeviceptr>(gate_weight.data),
                                reinterpret_cast<CUdeviceptr>(up_weight.data), mlp_hidden.driver()),
                            "suffix GeGLU gate/up");
                if (step == 0 && layer == 0) {
                    PrintParity("layer 0 suffix MLP hidden parity", mlp_hidden.get(),
                                golden_root + "/suffix_layer0_mlp_hidden.bf16",
                                kSuffixLength * kIntermediate);
                }
                CheckDriver(
                    dm05_suffix_mlp_down_default(driver_stream, mlp_hidden.driver(),
                                                 reinterpret_cast<CUdeviceptr>(down_weight.data),
                                                 mlp_output.driver()),
                    "suffix MLP down");
                if (step == 0 && layer == 0) {
                    PrintParity("layer 0 suffix MLP output parity", mlp_output.get(),
                                golden_root + "/suffix_layer0_mlp_output.bf16", kHiddenElements);
                }
                CheckDriver(dm05_suffix_post_ffn_norm_residual_default(
                                driver_stream, mlp_output.driver(), residual.driver(),
                                mlp_modulation + 2U * kHidden * 2U,
                                reinterpret_cast<CUdeviceptr>(post_feedforward.data),
                                suffix_next->driver()),
                            "suffix post-FFN norm/residual");
                if (step == 0 && layer == 0) {
                    PrintParity("layer 0 suffix output parity", suffix_next->get(),
                                golden_root + "/suffix_layer0_output.bf16", kHiddenElements);
                }
                std::swap(suffix_current, suffix_next);
            }

            const CUdeviceptr final_modulation = Bf16Offset(final_modulations, step * kModulation);
            CheckDriver(
                dm05_suffix_final_adarmsnorm_default(driver_stream, suffix_current->driver(),
                                                     final_modulation, final_hidden.driver()),
                "suffix final AdaRMSNorm");
            if (step == 0) {
                PrintParity("step 0 final hidden parity", final_hidden.get(),
                            golden_root + "/suffix_step0_final_hidden.bf16", kHiddenElements);
            }
            if (!action_output_plan->RunScaled(*cublas, final_hidden.get(),
                                               action_output_weight.data, action_current->get(),
                                               linear_update.get(), -0.1F, 1.0F, stream, &error)) {
                throw std::runtime_error(error);
            }
            CheckDriver(dm05_action_euler_bias_mask_default(
                            driver_stream, linear_update.driver(),
                            reinterpret_cast<CUdeviceptr>(action_output_bias.data),
                            action_mask.driver(), action_next->driver()),
                        "action Euler bias/mask");
            if (step == 0) {
                PrintParity("step 0 Euler output parity", action_next->get(),
                            golden_root + "/suffix_step0_output.bf16", kActionElements);
            }
            std::swap(action_current, action_next);
        }

        CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        const auto layer_error = CompareBfloat16(
            suffix_current->get(), golden_root + "/suffix_last_layer.bf16", kHiddenElements);
        const auto output_error =
            CompareBfloat16(action_current->get(), golden_root + "/output.bf16", kActionElements);
        std::cout << "suffix last-layer parity: max=" << layer_error.max_absolute
                  << ", mean=" << layer_error.mean_absolute << '\n';
        std::cout << "final action parity: max=" << output_error.max_absolute
                  << ", mean=" << output_error.mean_absolute << '\n';

        std::vector<std::uint16_t> first_action(kActionDimension);
        CheckCuda(cudaMemcpy(first_action.data(), action_current->get(),
                             first_action.size() * sizeof(first_action[0]), cudaMemcpyDeviceToHost),
                  "download first action");
        std::cout << "native first action:";
        for (std::size_t index = 0; index < 7; ++index) {
            std::cout << ' ' << Bfloat16ToFloat(first_action[index]);
        }
        std::cout << '\n';

        UnloadKernels();
        weights.reset();
        host_weights.reset();
        CheckCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

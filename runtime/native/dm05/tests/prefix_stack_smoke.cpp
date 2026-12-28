#include "dm05_cublaslt.h"
#include "dm05_device_weights.h"
#include "dm05_flex_block_metadata.h"
#include "dm05_kernels.h"
#include "dm05_tensorrt.h"
#include "dm05_weight_pack.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
#include "dm05_prefix_attn_postnorm_residual_prenorm_b704_linked.h"
#include "dm05_prefix_bf16_to_fp16_b704_linked.h"
#include "dm05_prefix_embedding_b704_linked.h"
#include "dm05_prefix_fp16_to_bf16_b704_linked.h"
#include "dm05_prefix_image_merge_b704_linked.h"
#include "dm05_prefix_input_rmsnorm_b704_linked.h"
#include "dm05_prefix_post_ffn_norm_residual_b704_linked.h"
#include "dm05_prefix_qkv_qknorm_rope_b704_linked.h"
}

namespace {

constexpr std::size_t kBucket = 704;
constexpr std::size_t kLanguageHidden = 2560;
constexpr std::size_t kQkvHidden = 4096;
constexpr std::size_t kAttentionHidden = 2048;
constexpr std::size_t kHeadDimension = 256;
constexpr std::size_t kQueryHeads = 8;
constexpr std::size_t kKeyValueHeads = 4;
constexpr std::size_t kLayers = 34;
constexpr std::size_t kImageFeatureElements = 2 * 256 * kLanguageHidden;
constexpr std::size_t kPrefixElements = kBucket * kLanguageHidden;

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

void WriteDeviceBfloat16(const void* source, const std::string& path, std::size_t elements) {
    std::vector<std::uint16_t> host(elements);
    CheckCuda(
        cudaMemcpy(host.data(), source, host.size() * sizeof(host[0]), cudaMemcpyDeviceToHost),
        "cudaMemcpy device-to-host for cache export");
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("cannot create " + path);
    }
    stream.write(reinterpret_cast<const char*>(host.data()),
                 static_cast<std::streamsize>(host.size() * sizeof(host[0])));
    if (!stream) {
        throw std::runtime_error("cannot write " + path);
    }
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

std::uint16_t FloatToBfloat16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

std::vector<std::uint16_t> BuildRope(const std::vector<std::int64_t>& attention_mask, double theta,
                                     double factor, bool cosine) {
    std::vector<std::int64_t> positions(kBucket);
    std::int64_t valid = 0;
    for (std::size_t index = 0; index < kBucket; ++index) {
        valid += attention_mask[index] != 0 ? 1 : 0;
        positions[index] = std::max<std::int64_t>(valid - 1, 0);
    }
    std::vector<std::uint16_t> output(kBucket * kHeadDimension);
    for (std::size_t token = 0; token < kBucket; ++token) {
        for (std::size_t dimension = 0; dimension < kHeadDimension / 2; ++dimension) {
            const double exponent = static_cast<double>(2 * dimension) / kHeadDimension;
            const double inverse_frequency = 1.0 / std::pow(theta, exponent);
            const double angle = static_cast<double>(positions[token]) * inverse_frequency / factor;
            const float value = static_cast<float>(cosine ? std::cos(angle) : std::sin(angle));
            const auto bf16 = FloatToBfloat16(value);
            output[token * kHeadDimension + dimension] = bf16;
            output[token * kHeadDimension + dimension + kHeadDimension / 2] = bf16;
        }
    }
    return output;
}

struct ErrorStats {
    float max_absolute = 0.0F;
    double mean_absolute = 0.0;
    std::size_t over_one_bf16_step = 0;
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
            throw std::runtime_error("non-finite value during prefix comparison");
        }
        const float error = std::abs(actual_value - expected_value);
        stats.max_absolute = std::max(stats.max_absolute, error);
        total += error;
        stats.over_one_bf16_step += static_cast<std::size_t>(error > 0.015625F);
    }
    stats.mean_absolute = total / static_cast<double>(elements);
    return stats;
}

ErrorStats ComparePrefixCacheBfloat16(const void* actual_device, const std::string& expected_path,
                                      std::size_t heads, std::size_t sequence_length,
                                      std::size_t head_dimension, std::size_t valid_tokens) {
    const std::size_t elements = heads * sequence_length * head_dimension;
    const auto expected = ReadFile<std::uint16_t>(expected_path, elements);
    std::vector<std::uint16_t> actual(elements);
    CheckCuda(cudaMemcpy(actual.data(), actual_device, elements * sizeof(actual[0]),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy device-to-host");
    ErrorStats stats;
    double total = 0.0;
    for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t token = 0; token < valid_tokens; ++token) {
            for (std::size_t dimension = 0; dimension < head_dimension; ++dimension) {
                const std::size_t index =
                    (head * sequence_length + token) * head_dimension + dimension;
                const float actual_value = Bfloat16ToFloat(actual[index]);
                const float expected_value = Bfloat16ToFloat(expected[index]);
                if (!std::isfinite(actual_value) || !std::isfinite(expected_value)) {
                    throw std::runtime_error(
                        "non-finite value during valid prefix cache comparison");
                }
                const float error = std::abs(actual_value - expected_value);
                stats.max_absolute = std::max(stats.max_absolute, error);
                total += error;
                stats.over_one_bf16_step += static_cast<std::size_t>(error > 0.015625F);
            }
        }
    }
    const std::size_t compared = heads * valid_tokens * head_dimension;
    stats.mean_absolute = total / static_cast<double>(compared);
    return stats;
}

const dm05::DeviceTensorView& RequireWeight(const dm05::DeviceWeightPack& pack,
                                            const std::string& name) {
    const auto* tensor = pack.Find(name);
    if (tensor == nullptr) {
        throw std::runtime_error("missing device weight: " + name);
    }
    return *tensor;
}

void LoadKernels() {
    dm05::AcquireDm05Kernels(10);
}

void UnloadKernels() {
    dm05::ReleaseDm05Kernels();
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5 && argc != 6) {
            std::cerr << "usage: " << argv[0]
                      << " WEIGHT_PACK END_TO_END_GOLDEN PREFIX_STAGE_GOLDEN "
                         "PREFIX_ENGINE_DIR [NATIVE_CACHE_OUTPUT_DIR]\n";
            return 2;
        }
        const std::string weight_path = argv[1];
        const std::string golden_root = argv[2];
        const std::string stage_root = argv[3];
        const std::string engine_root = argv[4];
        const std::string cache_output_root = argc == 6 ? argv[5] : "";
        if (!cache_output_root.empty()) {
            std::filesystem::create_directories(cache_output_root);
        }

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
        auto qkv_plan =
            dm05::Bf16GemmPlan::Create(*cublas, kBucket, kQkvHidden, kLanguageHidden, &error);
        auto output_plan =
            dm05::Bf16GemmPlan::Create(*cublas, kBucket, kLanguageHidden, kAttentionHidden, &error);
        if (qkv_plan == nullptr || output_plan == nullptr) {
            throw std::runtime_error(error);
        }

        std::vector<std::unique_ptr<dm05::TensorRtEngine>> mlp_engines;
        mlp_engines.reserve(kLayers);
        std::size_t trt_memory_bytes = 0;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            auto engine = dm05::TensorRtEngine::Open(engine_root + "/prefix_mlp_core_layer" +
                                                         std::to_string(layer) + "_fp16.engine",
                                                     &error);
            if (engine == nullptr) {
                throw std::runtime_error(error);
            }
            if (!engine->SetInputShape("hidden_states",
                                       {1, static_cast<std::int64_t>(kBucket),
                                        static_cast<std::int64_t>(kLanguageHidden)},
                                       &error)) {
                throw std::runtime_error(error);
            }
            trt_memory_bytes = std::max(trt_memory_bytes, engine->device_memory_bytes());
            mlp_engines.push_back(std::move(engine));
        }
        DeviceBuffer trt_memory(std::max<std::size_t>(trt_memory_bytes, 1));

        DeviceBuffer input_ids(kBucket * sizeof(std::int64_t));
        DeviceBuffer key_valid(kBucket * sizeof(std::int8_t));
        DeviceBuffer token_type(kBucket * sizeof(std::int64_t));
        DeviceBuffer image_groups(kBucket * sizeof(std::int64_t));
        DeviceBuffer attention_lse(kQueryHeads * kBucket * sizeof(float));
        DeviceBuffer attention_max(kQueryHeads * kBucket * sizeof(float));
        DeviceBuffer query_offset(sizeof(std::int64_t));
        const auto attention_metadata_layout = dm05::flex_attention::MetadataLayout(kBucket);
        DeviceBuffer attention_block_metadata(attention_metadata_layout.elements *
                                              sizeof(std::int32_t));
        DeviceBuffer image_features_fp16(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer image_features_bf16(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer hidden_a(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer hidden_b(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer normalized(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer qkv(kBucket * kQkvHidden * sizeof(std::uint16_t));
        DeviceBuffer query(kQueryHeads * kBucket * kHeadDimension * sizeof(std::uint16_t));
        DeviceBuffer key(kKeyValueHeads * kBucket * kHeadDimension * sizeof(std::uint16_t));
        DeviceBuffer value(kKeyValueHeads * kBucket * kHeadDimension * sizeof(std::uint16_t));
        DeviceBuffer attention_flex(kBucket * kAttentionHidden * sizeof(std::uint16_t));
        DeviceBuffer attention(kBucket * kAttentionHidden * sizeof(std::uint16_t));
        DeviceBuffer attention_projection(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer residual(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer mlp_input(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer mlp_input_fp16(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer mlp_output_fp16(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer mlp_output_bf16(kPrefixElements * sizeof(std::uint16_t));
        DeviceBuffer cosine_sliding(kBucket * kHeadDimension * sizeof(std::uint16_t));
        DeviceBuffer sine_sliding(kBucket * kHeadDimension * sizeof(std::uint16_t));
        DeviceBuffer cosine_full(kBucket * kHeadDimension * sizeof(std::uint16_t));
        DeviceBuffer sine_full(kBucket * kHeadDimension * sizeof(std::uint16_t));

        auto ids = ReadFile<std::int64_t>(golden_root + "/input_ids.i64", kBucket);
        auto attention_mask = ReadFile<std::int64_t>(golden_root + "/attention_mask.i64", kBucket);
        const std::size_t valid_prefix_tokens =
            static_cast<std::size_t>(std::count_if(attention_mask.begin(), attention_mask.end(),
                                                   [](std::int64_t value) { return value != 0; }));
        auto token_types_i64 = ReadFile<std::int64_t>(golden_root + "/token_type_ids.i64", kBucket);
        std::vector<std::int8_t> key_valid_host(kBucket);
        std::vector<std::int8_t> token_type_host(kBucket);
        std::vector<std::int32_t> image_groups_host(kBucket, -1);
        std::vector<std::int64_t> image_groups_kernel(kBucket, -1);
        std::int32_t image_group = -1;
        bool previous_image = false;
        for (std::size_t index = 0; index < kBucket; ++index) {
            key_valid_host[index] = attention_mask[index] != 0 ? 1 : 0;
            token_type_host[index] = static_cast<std::int8_t>(token_types_i64[index]);
            const bool image = token_type_host[index] == 1;
            if (image && !previous_image) {
                ++image_group;
            }
            image_groups_host[index] = image ? image_group : -1;
            image_groups_kernel[index] = image ? image_group : -1;
            previous_image = image;
        }
        Upload(ids, input_ids, stream);
        Upload(key_valid_host, key_valid, stream);
        Upload(token_types_i64, token_type, stream);
        Upload(image_groups_kernel, image_groups, stream);
        Upload(std::vector<std::int64_t>{0}, query_offset, stream);
        Upload(dm05::flex_attention::BuildBlockMetadata(kBucket, key_valid_host, token_type_host,
                                                        image_groups_host),
               attention_block_metadata, stream);

        const auto image_features =
            ReadFile<std::uint16_t>(golden_root + "/image_features.raw", kImageFeatureElements);
        CheckCuda(
            cudaMemsetAsync(image_features_fp16.get(), 0, image_features_fp16.bytes(), stream),
            "cudaMemsetAsync image features");
        CheckCuda(cudaMemcpyAsync(image_features_fp16.get(), image_features.data(),
                                  image_features.size() * sizeof(image_features[0]),
                                  cudaMemcpyHostToDevice, stream),
                  "upload image features");
        Upload(BuildRope(attention_mask, 10000.0, 1.0, true), cosine_sliding, stream);
        Upload(BuildRope(attention_mask, 10000.0, 1.0, false), sine_sliding, stream);
        Upload(BuildRope(attention_mask, 1'000'000.0, 8.0, true), cosine_full, stream);
        Upload(BuildRope(attention_mask, 1'000'000.0, 8.0, false), sine_full, stream);

        LoadKernels();
        const auto* exact_attention = dm05::FindBucketKernels(kBucket, 10);
        if (exact_attention == nullptr || exact_attention->attention_sliding == nullptr ||
            exact_attention->attention_full == nullptr ||
            exact_attention->attention_head_to_token == nullptr) {
            throw std::runtime_error("b704 exact attention backend is unavailable");
        }
        CheckDriver(dm05_prefix_fp16_to_bf16_b704_default(
                        driver_stream, image_features_fp16.driver(), image_features_bf16.driver()),
                    "convert image features to BF16");
        const auto image_error = CompareBfloat16(
            image_features_bf16.get(), stage_root + "/image_features.bf16", kImageFeatureElements);
        std::cout << "image conversion parity: max=" << image_error.max_absolute
                  << ", mean=" << image_error.mean_absolute << '\n';
        const auto& embedding = RequireWeight(*weights, "language.embed_tokens.weight");
        CheckDriver(dm05_prefix_embedding_b704_default(
                        driver_stream, input_ids.driver(),
                        reinterpret_cast<CUdeviceptr>(embedding.data), hidden_a.driver()),
                    "prefix embedding lookup");
        CheckDriver(dm05_prefix_image_merge_b704_default(driver_stream, input_ids.driver(),
                                                         image_features_bf16.driver(),
                                                         hidden_a.driver()),
                    "prefix image merge");
        const auto merged_error = CompareBfloat16(
            hidden_a.get(), stage_root + "/merged_embeddings.bf16", kPrefixElements);
        std::cout << "merged embedding parity: max=" << merged_error.max_absolute
                  << ", mean=" << merged_error.mean_absolute << '\n';

        DeviceBuffer* hidden_current = &hidden_a;
        DeviceBuffer* hidden_next = &hidden_b;
        float worst_valid_key_max = 0.0F;
        float worst_valid_value_max = 0.0F;
        double worst_valid_key_mean = 0.0;
        double worst_valid_value_mean = 0.0;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const std::string prefix = "language.layers." + std::to_string(layer);
            const auto& input_norm = RequireWeight(*weights, prefix + ".input_norm.weight");
            const auto& qkv_weight = RequireWeight(*weights, prefix + ".attn.qkv.weight");
            const auto& q_norm = RequireWeight(*weights, prefix + ".attn.q_norm.weight");
            const auto& k_norm = RequireWeight(*weights, prefix + ".attn.k_norm.weight");
            const auto& output_weight = RequireWeight(*weights, prefix + ".attn.o.weight");
            const auto& post_attention =
                RequireWeight(*weights, prefix + ".post_attention_norm.weight");
            const auto& pre_feedforward =
                RequireWeight(*weights, prefix + ".pre_feedforward_norm.weight");
            const auto& post_feedforward =
                RequireWeight(*weights, prefix + ".post_feedforward_norm.weight");

            CheckDriver(dm05_prefix_input_rmsnorm_b704_default(
                            driver_stream, hidden_current->driver(),
                            reinterpret_cast<CUdeviceptr>(input_norm.data), normalized.driver()),
                        "prefix input RMSNorm");
            if (layer == 0) {
                const auto normalized_error = CompareBfloat16(
                    normalized.get(), stage_root + "/normalized.bf16", kPrefixElements);
                std::cout << "layer 0 RMSNorm parity: max=" << normalized_error.max_absolute
                          << ", mean=" << normalized_error.mean_absolute << '\n';
            }
            if (layer <= 1) {
                const auto normalized_error = CompareBfloat16(
                    normalized.get(),
                    golden_root + "/eager_layer" + std::to_string(layer) + "_normalized.bf16",
                    kPrefixElements);
                std::cout << "layer " << layer
                          << " captured RMSNorm parity: max=" << normalized_error.max_absolute
                          << ", mean=" << normalized_error.mean_absolute << '\n';
            }
            if (!qkv_plan->Run(*cublas, normalized.get(), qkv_weight.data, qkv.get(), stream,
                               &error)) {
                throw std::runtime_error(error);
            }
            if (layer == 0) {
                const auto qkv_error =
                    CompareBfloat16(qkv.get(), stage_root + "/qkv.bf16", kBucket * kQkvHidden);
                std::cout << "layer 0 QKV GEMM parity: max=" << qkv_error.max_absolute
                          << ", mean=" << qkv_error.mean_absolute << '\n';
            }
            const bool full_attention = (layer + 1) % 6 == 0;
            const auto& cosine = full_attention ? cosine_full : cosine_sliding;
            const auto& sine = full_attention ? sine_full : sine_sliding;
            CheckDriver(dm05_prefix_qkv_qknorm_rope_b704_default(
                            driver_stream, qkv.driver(), reinterpret_cast<CUdeviceptr>(q_norm.data),
                            reinterpret_cast<CUdeviceptr>(k_norm.data), cosine.driver(),
                            sine.driver(), query.driver(), key.driver(), value.driver()),
                        "prefix QKV/QKNorm/RoPE");
            if (layer == 0) {
                const auto raw_value_error =
                    CompareBfloat16(value.get(), stage_root + "/raw_value.bf16",
                                    kKeyValueHeads * kBucket * kHeadDimension);
                std::cout << "layer 0 raw V parity: max=" << raw_value_error.max_absolute
                          << ", mean=" << raw_value_error.mean_absolute << '\n';
            }

            const std::size_t cache_elements = kKeyValueHeads * kBucket * kHeadDimension;
            const ErrorStats key_error = CompareBfloat16(
                key.get(), golden_root + "/prefix_key_" + std::to_string(layer) + ".bf16",
                cache_elements);
            const ErrorStats value_error = CompareBfloat16(
                value.get(), golden_root + "/prefix_value_" + std::to_string(layer) + ".bf16",
                cache_elements);
            const ErrorStats valid_key_error = ComparePrefixCacheBfloat16(
                key.get(), golden_root + "/prefix_key_" + std::to_string(layer) + ".bf16",
                kKeyValueHeads, kBucket, kHeadDimension, valid_prefix_tokens);
            const ErrorStats valid_value_error = ComparePrefixCacheBfloat16(
                value.get(), golden_root + "/prefix_value_" + std::to_string(layer) + ".bf16",
                kKeyValueHeads, kBucket, kHeadDimension, valid_prefix_tokens);
            std::cout << "layer " << layer << " KV parity all: key(max=" << key_error.max_absolute
                      << ", mean=" << key_error.mean_absolute
                      << "), value(max=" << value_error.max_absolute
                      << ", mean=" << value_error.mean_absolute << ")\n";
            std::cout << "layer " << layer
                      << " KV parity valid: key(max=" << valid_key_error.max_absolute
                      << ", mean=" << valid_key_error.mean_absolute
                      << "), value(max=" << valid_value_error.max_absolute
                      << ", mean=" << valid_value_error.mean_absolute << ")\n";
            worst_valid_key_max = std::max(worst_valid_key_max, valid_key_error.max_absolute);
            worst_valid_value_max = std::max(worst_valid_value_max, valid_value_error.max_absolute);
            worst_valid_key_mean = std::max(worst_valid_key_mean, valid_key_error.mean_absolute);
            worst_valid_value_mean =
                std::max(worst_valid_value_mean, valid_value_error.mean_absolute);
            if (!cache_output_root.empty()) {
                WriteDeviceBfloat16(
                    key.get(), cache_output_root + "/prefix_key_" + std::to_string(layer) + ".bf16",
                    cache_elements);
                WriteDeviceBfloat16(value.get(),
                                    cache_output_root + "/prefix_value_" + std::to_string(layer) +
                                        ".bf16",
                                    cache_elements);
            }

            const auto attention_kernel = (layer + 1U) % 6U == 0U
                                              ? exact_attention->attention_full
                                              : exact_attention->attention_sliding;
            CheckDriver(
                attention_kernel(
                    driver_stream, query.driver(), key.driver(), value.driver(),
                    attention_lse.driver(), attention_max.driver(),
                    attention_block_metadata.driver() +
                        attention_metadata_layout.partial_count_offset * sizeof(std::int32_t),
                    attention_block_metadata.driver() +
                        attention_metadata_layout.partial_index_offset * sizeof(std::int32_t),
                    attention_block_metadata.driver() +
                        attention_metadata_layout.full_count_offset * sizeof(std::int32_t),
                    attention_block_metadata.driver() +
                        attention_metadata_layout.full_index_offset * sizeof(std::int32_t),
                    query_offset.driver(), token_type.driver(), image_groups.driver(),
                    key_valid.driver(), attention_flex.driver()),
                "prefix GQA attention");
            CheckDriver(exact_attention->attention_head_to_token(
                            driver_stream, attention_flex.driver(), attention.driver()),
                        "prefix attention head-to-token transpose");
            if (layer <= 1) {
                const auto attention_output_error = CompareBfloat16(
                    attention.get(),
                    golden_root + "/eager_layer" + std::to_string(layer) + "_attention_output.bf16",
                    kBucket * kAttentionHidden);
                std::cout << "layer " << layer
                          << " attention output parity: max=" << attention_output_error.max_absolute
                          << ", mean=" << attention_output_error.mean_absolute << '\n';
            }
            if (!output_plan->Run(*cublas, attention.get(), output_weight.data,
                                  attention_projection.get(), stream, &error)) {
                throw std::runtime_error(error);
            }
            if (layer == 0) {
                const auto attention_error = CompareBfloat16(
                    attention_projection.get(),
                    golden_root + "/eager_layer0_attention_projection.bf16", kPrefixElements);
                std::cout << "layer 0 attention projection parity: max="
                          << attention_error.max_absolute
                          << ", mean=" << attention_error.mean_absolute << '\n';
            }
            CheckDriver(dm05_prefix_attn_postnorm_residual_prenorm_b704_default(
                            driver_stream, attention_projection.driver(), hidden_current->driver(),
                            reinterpret_cast<CUdeviceptr>(post_attention.data),
                            reinterpret_cast<CUdeviceptr>(pre_feedforward.data), residual.driver(),
                            mlp_input.driver()),
                        "prefix post-attention norms");
            if (layer == 0) {
                const auto residual_error = CompareBfloat16(
                    residual.get(), golden_root + "/eager_layer0_attention_residual.bf16",
                    kPrefixElements);
                const auto mlp_input_error = CompareBfloat16(
                    mlp_input.get(), golden_root + "/eager_layer0_mlp_input.bf16", kPrefixElements);
                std::cout << "layer 0 attention residual parity: max="
                          << residual_error.max_absolute
                          << ", mean=" << residual_error.mean_absolute << '\n';
                std::cout << "layer 0 MLP input parity: max=" << mlp_input_error.max_absolute
                          << ", mean=" << mlp_input_error.mean_absolute << '\n';
            }
            CheckDriver(dm05_prefix_bf16_to_fp16_b704_default(driver_stream, mlp_input.driver(),
                                                              mlp_input_fp16.driver()),
                        "prefix MLP BF16-to-FP16");

            auto& engine = *mlp_engines[layer];
            if (!engine.SetDeviceMemory(trt_memory.get(), trt_memory.bytes(), &error) ||
                !engine.SetTensorAddress("hidden_states", mlp_input_fp16.get(), &error) ||
                !engine.SetTensorAddress("layer_out", mlp_output_fp16.get(), &error) ||
                !engine.Enqueue(stream, &error)) {
                throw std::runtime_error(error);
            }
            CheckDriver(dm05_prefix_fp16_to_bf16_b704_default(
                            driver_stream, mlp_output_fp16.driver(), mlp_output_bf16.driver()),
                        "prefix MLP FP16-to-BF16");
            if (layer == 0) {
                const auto mlp_output_error =
                    CompareBfloat16(mlp_output_bf16.get(),
                                    golden_root + "/eager_layer0_mlp_output.bf16", kPrefixElements);
                std::cout << "layer 0 MLP output parity: max=" << mlp_output_error.max_absolute
                          << ", mean=" << mlp_output_error.mean_absolute << '\n';
            }
            CheckDriver(dm05_prefix_post_ffn_norm_residual_b704_default(
                            driver_stream, mlp_output_bf16.driver(), residual.driver(),
                            reinterpret_cast<CUdeviceptr>(post_feedforward.data),
                            hidden_next->driver()),
                        "prefix post-FFN norm/residual");
            if (layer == 0) {
                const auto layer_output_error = CompareBfloat16(
                    hidden_next->get(), golden_root + "/eager_layer0_output.bf16", kPrefixElements);
                std::cout << "layer 0 output parity: max=" << layer_output_error.max_absolute
                          << ", mean=" << layer_output_error.mean_absolute << '\n';
            }
            std::swap(hidden_current, hidden_next);
        }

        CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        std::cout << "full native prefix stack completed for " << kLayers << " layers at bucket "
                  << kBucket << '\n';
        std::cout << "worst valid-prefix KV error: key(max=" << worst_valid_key_max
                  << ", mean=" << worst_valid_key_mean << "), value(max=" << worst_valid_value_max
                  << ", mean=" << worst_valid_value_mean << ")\n";
        UnloadKernels();
        mlp_engines.clear();
        weights.reset();
        host_weights.reset();
        CheckCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

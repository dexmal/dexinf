#include "dm05_runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T> std::vector<T> ReadFile(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    const auto bytes = static_cast<std::size_t>(stream.tellg());
    if (bytes % sizeof(T) != 0) {
        throw std::runtime_error("invalid tensor bytes in " + path);
    }
    stream.seekg(0);
    std::vector<T> output(bytes / sizeof(T));
    stream.read(reinterpret_cast<char*>(output.data()), static_cast<std::streamsize>(bytes));
    if (!stream) {
        throw std::runtime_error("cannot read " + path);
    }
    return output;
}

float Bfloat16ToFloat(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

std::vector<float> ReadBfloat16AsFloat(const std::string& path) {
    const auto input = ReadFile<std::uint16_t>(path);
    std::vector<float> output(input.size());
    std::transform(input.begin(), input.end(), output.begin(), Bfloat16ToFloat);
    return output;
}

std::uint16_t FloatToHalfBits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    std::uint32_t mantissa = bits & 0x7fffffU;

    if (exponent == 0xffU) {
        return static_cast<std::uint16_t>(sign | (mantissa == 0U ? 0x7c00U : 0x7e00U));
    }

    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return sign;
        }
        mantissa |= 0x800000U;
        const int shift = 14 - half_exponent;
        std::uint32_t rounded = mantissa >> shift;
        const std::uint32_t remainder = mantissa & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1U))) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }

    std::uint32_t rounded = (static_cast<std::uint32_t>(half_exponent) << 10U) | (mantissa >> 13U);
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U || (remainder == 0x1000U && (rounded & 1U))) {
        ++rounded;
    }
    return static_cast<std::uint16_t>(sign | rounded);
}

std::vector<std::uint16_t> ReadFloatAsHalfBits(const std::string& path) {
    const auto input = ReadFile<float>(path);
    std::vector<std::uint16_t> output(input.size());
    std::transform(input.begin(), input.end(), output.begin(), FloatToHalfBits);
    return output;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6 && argc != 11) {
            std::cerr << "usage: " << argv[0]
                      << " WEIGHT_PACK VISION_ENGINE PREFIX_ENGINE_DIR GOLDEN_DIR "
                         "REPEATS [legacy|snapflow1 DIFFUSION_STEPS REQUEST_LENGTH "
                         "MAX_TOLERANCE MEAN_TOLERANCE]\n";
            return 2;
        }
        const std::string golden = argv[4];
        const int repeats = std::stoi(argv[5]);
        if (repeats <= 0) {
            throw std::invalid_argument("REPEATS must be positive");
        }
        const bool snapflow = argc == 11 && std::string(argv[6]) == "snapflow1";
        if (argc == 11 && !snapflow && std::string(argv[6]) != "legacy") {
            throw std::invalid_argument("sampling mode must be legacy or snapflow1");
        }
        const std::size_t diffusion_steps =
            argc == 11 ? static_cast<std::size_t>(std::stoul(argv[7])) : 10U;
        const std::size_t request_length =
            argc == 11 ? static_cast<std::size_t>(std::stoul(argv[8])) : 581U;
        const float maximum_tolerance = argc == 11 ? std::stof(argv[9]) : 0.02F;
        const double mean_tolerance = argc == 11 ? std::stod(argv[10]) : 0.02;
        const char* all_buckets_env = std::getenv("DM05_RUNTIME_SMOKE_ALL_BUCKETS");
        const bool all_buckets = all_buckets_env != nullptr && std::string(all_buckets_env) == "1";
        // Production snapflow_19000 contracts pin b704.  The opt-in all-bucket
        // mode additionally catches fallback table and legacy-mask ABI drift.
        const std::vector<std::size_t> buckets =
            all_buckets ? std::vector<std::size_t>{576, 704, 768, 896, 1024}
                        : std::vector<std::size_t>{704};
        std::array<std::string, 34> prefix_engine_paths;
        std::array<const char*, 34> prefix_engine_path_pointers{};
        for (std::size_t layer = 0; layer < prefix_engine_paths.size(); ++layer) {
            prefix_engine_paths[layer] =
                (std::filesystem::path(argv[3]) /
                 ("prefix_mlp_core_layer" + std::to_string(layer) + "_fp16.engine"))
                    .string();
            prefix_engine_path_pointers[layer] = prefix_engine_paths[layer].c_str();
        }
        const Dm05RuntimeConfig config = {
            .abi_version = DM05_RUNTIME_ABI_VERSION,
            .cuda_device = 0,
            .weight_pack_path = argv[1],
            .vision_engine_path = argv[2],
            .prefix_mlp_engine_paths = prefix_engine_path_pointers.data(),
            .prefix_mlp_engine_count = prefix_engine_path_pointers.size(),
            .prefix_buckets = buckets.data(),
            .prefix_bucket_count = buckets.size(),
            .diffusion_steps = diffusion_steps,
            .sampling_mode = snapflow ? DM05_SAMPLING_SNAPFLOW1 : DM05_SAMPLING_LEGACY_EULER,
            .snapflow_velocity_clip = 20.0F,
            .prefix_mlp_backend = DM05_PREFIX_MLP_FP8_TENSORRT,
            .image_count = 2,
            .chunk_size = 10,
        };
        std::array<char, 2048> error{};
        Dm05Runtime* runtime = nullptr;
        if (dm05_runtime_create(&config, &runtime, error.data(), error.size()) != 0) {
            throw std::runtime_error(error.data());
        }
        std::cout << "native profile buckets:";
        for (const std::size_t bucket : buckets) {
            std::cout << ' ' << bucket;
        }
        std::cout << '\n';

        const auto images = ReadFloatAsHalfBits(golden + "/pixel_values.f32");
        const auto ids = ReadFile<std::int64_t>(golden + "/input_ids.i64");
        const auto attention = ReadFile<std::int64_t>(golden + "/attention_mask.i64");
        const auto types = ReadFile<std::int64_t>(golden + "/token_type_ids.i64");
        const auto noise = ReadBfloat16AsFloat(golden + "/diffusion_noise.bf16");
        const auto action_mask = ReadBfloat16AsFloat(golden + "/action_mask.bf16");
        const auto expected = ReadBfloat16AsFloat(golden + "/output.bf16");
        if (request_length == 0 || request_length > ids.size() ||
            request_length > attention.size() || request_length > types.size()) {
            throw std::invalid_argument("request length exceeds golden tensors");
        }
        const Dm05InferRequest request = {
            .images = images.data(),
            .images_len = images.size(),
            .input_ids = ids.data(),
            .prefix_len = request_length,
            .attention_mask = attention.data(),
            .token_type_ids = types.data(),
            .diffusion_noise = noise.data(),
            .diffusion_noise_len = noise.size(),
            .action_mask = action_mask.data(),
            .action_mask_len = action_mask.size(),
        };
        std::array<float, 320> actions{};
        Dm05InferResponse response = {
            .actions = actions.data(),
            .actions_capacity = actions.size(),
            .actions_len = 0,
            .prefix_bucket = 0,
            .cuda_graph_nodes = 0,
            .suffix_iterations = 0,
            .suffix_layer_executions = 0,
            .policy_call_index = 0,
            .cumulative_suffix_iterations = 0,
            .model_latency_ms = 0.0,
            .host_prepare_latency_ms = 0.0,
            .input_upload_gpu_ms = 0.0,
            .vision_gpu_ms = 0.0,
            .graph_gpu_ms = 0.0,
            .output_copy_gpu_ms = 0.0,
        };
        std::vector<double> latencies;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            if (dm05_runtime_infer(runtime, &request, &response, error.data(), error.size()) != 0) {
                dm05_runtime_destroy(runtime);
                throw std::runtime_error(error.data());
            }
            const std::uint64_t expected_calls = static_cast<std::uint64_t>(repeat) + 1U;
            if (response.cuda_graph_nodes == 0 || response.suffix_iterations != diffusion_steps ||
                response.suffix_layer_executions != diffusion_steps * 34U ||
                response.policy_call_index != expected_calls ||
                response.cumulative_suffix_iterations != expected_calls * diffusion_steps) {
                dm05_runtime_destroy(runtime);
                throw std::runtime_error("suffix policy-call audit counter mismatch");
            }
            latencies.push_back(response.model_latency_ms);
        }
        float maximum = 0.0F;
        double total = 0.0;
        for (std::size_t index = 0; index < actions.size(); ++index) {
            const float difference = std::abs(actions[index] - expected[index]);
            maximum = std::max(maximum, difference);
            total += difference;
        }
        std::sort(latencies.begin(), latencies.end());
        const double mean = total / actions.size();
        std::cout << "native runtime parity: max=" << maximum << ", mean=" << mean << '\n';
        std::cout << "native suffix audit: policy_calls=" << response.policy_call_index
                  << ", cuda_graph_nodes=" << response.cuda_graph_nodes
                  << ", suffix_iterations_per_call=" << response.suffix_iterations
                  << ", suffix_layers_per_call=" << response.suffix_layer_executions
                  << ", cumulative_suffix_iterations=" << response.cumulative_suffix_iterations
                  << '\n';
        std::cout << "native runtime latency: min=" << latencies.front()
                  << " ms, median=" << latencies[latencies.size() / 2]
                  << " ms, max=" << latencies.back() << " ms\n";
        std::cout << "first action:";
        for (std::size_t index = 0; index < 7; ++index) {
            std::cout << ' ' << actions[index];
        }
        std::cout << '\n';
        dm05_runtime_destroy(runtime);
        return maximum <= maximum_tolerance && mean <= mean_tolerance ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

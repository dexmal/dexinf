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
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
#include "dm05_modulation_bias_linked.h"
#include "dm05_time_bias_silu_linked.h"
}

namespace {

constexpr std::size_t kSteps = 10;
constexpr std::size_t kLayers = 34;
constexpr std::size_t kHidden = 1024;
constexpr std::size_t kModulation = 3072;

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void CheckDriver(CUresult status, std::string_view operation) {
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(operation) + ": " +
                             (message == nullptr ? "CUDA driver error" : message));
}

class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCuda(cudaMalloc(&pointer_, bytes), "cudaMalloc");
    }
    ~DeviceBuffer() {
        static_cast<void>(cudaFree(pointer_));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* get() const {
        return pointer_;
    }
    CUdeviceptr driver() const {
        return reinterpret_cast<CUdeviceptr>(pointer_);
    }

  private:
    void* pointer_ = nullptr;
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

std::vector<std::uint16_t> BuildTimeEmbedding() {
    std::vector<std::uint16_t> output(kSteps * kHidden);
    for (std::size_t step = 0; step < kSteps; ++step) {
        const float time =
            Bfloat16ToFloat(FloatToBfloat16(1.0F - static_cast<float>(step) / kSteps));
        for (std::size_t index = 0; index < kHidden / 2; ++index) {
            const float fraction = static_cast<float>(index) / static_cast<float>(kHidden / 2 - 1);
            const float period = 0.004F * std::pow(1000.0F, fraction);
            const float angle = time * (2.0F * std::numbers::pi_v<float>) / period;
            output[step * kHidden + index] = FloatToBfloat16(std::sin(angle));
            output[step * kHidden + index + kHidden / 2] = FloatToBfloat16(std::cos(angle));
        }
    }
    return output;
}

const dm05::DeviceTensorView& RequireWeight(const dm05::DeviceWeightPack& pack,
                                            const std::string& name) {
    const auto* tensor = pack.Find(name);
    if (tensor == nullptr) {
        throw std::runtime_error("missing device weight: " + name);
    }
    return *tensor;
}

std::vector<std::uint16_t> ReadBfloat16(const std::string& path, std::size_t elements) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream || static_cast<std::size_t>(stream.tellg()) != elements * 2U) {
        throw std::runtime_error("invalid golden tensor: " + path);
    }
    stream.seekg(0);
    std::vector<std::uint16_t> output(elements);
    stream.read(reinterpret_cast<char*>(output.data()),
                static_cast<std::streamsize>(elements * 2U));
    return output;
}

void Compare(const DeviceBuffer& actual, const std::string& path, std::size_t elements,
             std::string_view label) {
    auto expected = ReadBfloat16(path, elements);
    std::vector<std::uint16_t> host(elements);
    CheckCuda(cudaMemcpy(host.data(), actual.get(), elements * 2U, cudaMemcpyDeviceToHost),
              "download modulation");
    float maximum = 0.0F;
    double total = 0.0;
    for (std::size_t index = 0; index < elements; ++index) {
        const float error =
            std::abs(Bfloat16ToFloat(host[index]) - Bfloat16ToFloat(expected[index]));
        maximum = std::max(maximum, error);
        total += error;
    }
    std::cout << label << ": max=" << maximum << ", mean=" << total / static_cast<double>(elements)
              << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr << "usage: " << argv[0] << " WEIGHT_PACK GOLDEN_DIR\n";
            return 2;
        }
        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        cudaStream_t stream = nullptr;
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        const CUstream driver_stream = reinterpret_cast<CUstream>(stream);

        std::string error;
        auto host_weights = dm05::WeightPack::Open(argv[1], &error);
        if (host_weights == nullptr) {
            throw std::runtime_error(error);
        }
        auto weights = dm05::DeviceWeightPack::Upload(*host_weights, stream, &error);
        auto cublas = dm05::CublasLtContext::Create(64ULL << 20U, &error);
        if (weights == nullptr || cublas == nullptr) {
            throw std::runtime_error(error);
        }
        auto time_plan = dm05::Bf16GemmPlan::Create(*cublas, kSteps, kHidden, kHidden, &error);
        auto modulation_plan =
            dm05::Bf16GemmPlan::Create(*cublas, kSteps, kModulation, kHidden, &error);
        if (time_plan == nullptr || modulation_plan == nullptr) {
            throw std::runtime_error(error);
        }

        DeviceBuffer time_embedding(kSteps * kHidden * 2U);
        DeviceBuffer time_scratch(kSteps * kHidden * 2U);
        DeviceBuffer cond_a(kSteps * kHidden * 2U);
        DeviceBuffer cond_b(kSteps * kHidden * 2U);
        DeviceBuffer modulation_scratch(kSteps * kModulation * 2U);
        DeviceBuffer input_modulations(kLayers * kSteps * kModulation * 2U);
        DeviceBuffer mlp_modulations(kLayers * kSteps * kModulation * 2U);
        DeviceBuffer final_modulation(kSteps * kModulation * 2U);
        const auto time_host = BuildTimeEmbedding();
        CheckCuda(cudaMemcpyAsync(time_embedding.get(), time_host.data(), time_host.size() * 2U,
                                  cudaMemcpyHostToDevice, stream),
                  "upload time embedding");

        load_dm05_time_bias_silu();
        load_dm05_modulation_bias();
        const auto& time_in_weight = RequireWeight(*weights, "time.mlp_in.weight");
        const auto& time_in_bias = RequireWeight(*weights, "time.mlp_in.bias");
        const auto& time_out_weight = RequireWeight(*weights, "time.mlp_out.weight");
        const auto& time_out_bias = RequireWeight(*weights, "time.mlp_out.bias");
        if (!time_plan->Run(*cublas, time_embedding.get(), time_in_weight.data, time_scratch.get(),
                            stream, &error)) {
            throw std::runtime_error(error);
        }
        CheckDriver(dm05_time_bias_silu_default(driver_stream, time_scratch.driver(),
                                                reinterpret_cast<CUdeviceptr>(time_in_bias.data),
                                                cond_a.driver()),
                    "time input bias/SiLU");
        if (!time_plan->Run(*cublas, cond_a.get(), time_out_weight.data, time_scratch.get(), stream,
                            &error)) {
            throw std::runtime_error(error);
        }
        CheckDriver(dm05_time_bias_silu_default(driver_stream, time_scratch.driver(),
                                                reinterpret_cast<CUdeviceptr>(time_out_bias.data),
                                                cond_b.driver()),
                    "time output bias/SiLU");

        auto build_modulation = [&](const std::string& name, CUdeviceptr output) {
            const auto& weight = RequireWeight(*weights, name + ".weight");
            const auto& bias = RequireWeight(*weights, name + ".bias");
            if (!modulation_plan->Run(*cublas, cond_b.get(), weight.data, modulation_scratch.get(),
                                      stream, &error)) {
                throw std::runtime_error(error);
            }
            CheckDriver(dm05_modulation_bias_default(driver_stream, modulation_scratch.driver(),
                                                     reinterpret_cast<CUdeviceptr>(bias.data),
                                                     output),
                        "modulation bias");
        };
        constexpr std::size_t layer_bytes = kSteps * kModulation * 2U;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            build_modulation("action.modulation.input." + std::to_string(layer),
                             input_modulations.driver() + layer * layer_bytes);
            build_modulation("action.modulation.mlp." + std::to_string(layer),
                             mlp_modulations.driver() + layer * layer_bytes);
        }
        build_modulation("action.modulation.final", final_modulation.driver());
        CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");

        const std::string golden = argv[2];
        Compare(input_modulations, golden + "/input_modulations.bf16",
                kLayers * kSteps * kModulation, "input modulation parity");
        Compare(mlp_modulations, golden + "/mlp_modulations.bf16", kLayers * kSteps * kModulation,
                "MLP modulation parity");
        Compare(final_modulation, golden + "/final_modulation.bf16", kSteps * kModulation,
                "final modulation parity");

        unload_dm05_modulation_bias();
        unload_dm05_time_bias_silu();
        CheckCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

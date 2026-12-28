#include "dm05_cublaslt.h"
#include "dm05_weight_pack.h"

#include <cuda_runtime_api.h>

#include <bit>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<std::uint16_t> ReadBf16(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return {};
    }
    const auto bytes = stream.tellg();
    if (bytes <= 0 || bytes % 2 != 0) {
        return {};
    }
    stream.seekg(0);
    std::vector<std::uint16_t> value(static_cast<std::size_t>(bytes) / 2);
    stream.read(reinterpret_cast<char*>(value.data()), bytes);
    return value;
}

float Bf16ToFloat(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

bool CudaOk(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }
    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 9 && argc != 11) {
        std::cerr << "usage: cublaslt_gemm_smoke PACK WEIGHT INPUT EXPECTED M N K "
                     "MAX_ABS_ERROR [BIAS ACTION_MASK]\n";
        return 2;
    }
    const auto m = std::stoll(argv[5]);
    const auto n = std::stoll(argv[6]);
    const auto k = std::stoll(argv[7]);
    const float tolerance = std::stof(argv[8]);
    if (m <= 0 || n <= 0 || k <= 0) {
        std::cerr << "GEMM dimensions must be positive\n";
        return 1;
    }
    const auto m_size = static_cast<std::size_t>(m);
    const auto n_size = static_cast<std::size_t>(n);
    const auto k_size = static_cast<std::size_t>(k);
    std::string error;
    auto pack = dm05::WeightPack::Open(argv[1], &error);
    const auto* weight = pack == nullptr ? nullptr : pack->Find(argv[2]);
    auto input = ReadBf16(argv[3]);
    const auto expected = ReadBf16(argv[4]);
    const auto* bias = argc == 11 && pack != nullptr ? pack->Find(argv[9]) : nullptr;
    const auto action_mask = argc == 11 ? ReadBf16(argv[10]) : std::vector<std::uint16_t>{};
    if (pack == nullptr || weight == nullptr || weight->shape.size() != 2 ||
        weight->shape[0] != k_size || weight->shape[1] != n_size ||
        input.size() != m_size * k_size || expected.size() != m_size * n_size ||
        (argc == 11 && (bias == nullptr || bias->bytes != n_size * sizeof(std::uint16_t) ||
                        action_mask.size() != k_size))) {
        std::cerr << "invalid GEMM golden or weight contract: " << error << '\n';
        return 1;
    }
    if (argc == 11) {
        for (std::size_t row = 0; row < m_size; ++row) {
            for (std::size_t column = 0; column < k_size; ++column) {
                if (action_mask[column] == 0) {
                    input[row * k_size + column] = 0;
                }
            }
        }
    }

    void* device_input = nullptr;
    void* device_weight = nullptr;
    void* device_bias = nullptr;
    void* device_output = nullptr;
    cudaStream_t stream = nullptr;
    const std::size_t input_bytes = input.size() * sizeof(input[0]);
    const std::size_t output_bytes = expected.size() * sizeof(expected[0]);
    if (!CudaOk(cudaStreamCreate(&stream), "cudaStreamCreate") ||
        !CudaOk(cudaMalloc(&device_input, input_bytes), "cudaMalloc input") ||
        !CudaOk(cudaMalloc(&device_weight, weight->bytes), "cudaMalloc weight") ||
        (bias != nullptr && !CudaOk(cudaMalloc(&device_bias, bias->bytes), "cudaMalloc bias")) ||
        !CudaOk(cudaMalloc(&device_output, output_bytes), "cudaMalloc output") ||
        !CudaOk(cudaMemcpyAsync(device_input, input.data(), input_bytes, cudaMemcpyHostToDevice,
                                stream),
                "copy input") ||
        !CudaOk(cudaMemcpyAsync(device_weight, weight->data, weight->bytes, cudaMemcpyHostToDevice,
                                stream),
                "copy weight") ||
        (bias != nullptr && !CudaOk(cudaMemcpyAsync(device_bias, bias->data, bias->bytes,
                                                    cudaMemcpyHostToDevice, stream),
                                    "copy bias"))) {
        return 1;
    }
    auto context = dm05::CublasLtContext::Create(64 * 1024 * 1024, &error);
    auto plan = context == nullptr ? nullptr
                : bias == nullptr
                    ? dm05::Bf16GemmPlan::Create(*context, m, n, k, &error)
                    : dm05::Bf16GemmPlan::CreateWithBias(*context, m, n, k, device_bias, &error);
    if (plan == nullptr ||
        !plan->Run(*context, device_input, device_weight, device_output, stream, &error)) {
        std::cerr << "cannot execute cuBLASLt GEMM: " << error << '\n';
        return 1;
    }
    std::vector<std::uint16_t> actual(expected.size());
    if (!CudaOk(cudaMemcpyAsync(actual.data(), device_output, output_bytes, cudaMemcpyDeviceToHost,
                                stream),
                "copy output") ||
        !CudaOk(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) {
        return 1;
    }

    float max_abs = 0.0F;
    double mean_abs = 0.0;
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const float difference =
            std::abs(Bf16ToFloat(actual[index]) - Bf16ToFloat(expected[index]));
        max_abs = std::max(max_abs, difference);
        mean_abs += difference;
        mismatches += static_cast<std::size_t>(actual[index] != expected[index]);
    }
    mean_abs /= static_cast<double>(actual.size());
    if (!std::isfinite(max_abs) || max_abs > tolerance) {
        std::cerr << "cuBLASLt GEMM parity failed: max_abs=" << max_abs << ", mean_abs=" << mean_abs
                  << ", mismatches=" << mismatches << '/' << actual.size() << '\n';
        return 1;
    }
    std::cout << "cuBLASLt GEMM parity passed: max_abs=" << max_abs << ", mean_abs=" << mean_abs
              << ", mismatches=" << mismatches << '/' << actual.size() << '\n';
    cudaFree(device_output);
    cudaFree(device_bias);
    cudaFree(device_weight);
    cudaFree(device_input);
    cudaStreamDestroy(stream);
    return 0;
}

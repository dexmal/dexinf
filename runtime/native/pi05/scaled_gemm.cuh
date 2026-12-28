#pragma once

#include "dexinf/cuda/scaled_gemm.h"

#include <cerrno>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

namespace pi05::scaled_gemm {

inline int EnvironmentHeuristic(int rows, int columns, int inner, bool fp4) {
    const std::string name = std::string("PI05_PORT_GEMM_") + (fp4 ? "fp4_" : "fp8_") +
                             std::to_string(rows) + "_" + std::to_string(columns) + "_" +
                             std::to_string(inner);
    const char* value = std::getenv(name.c_str());
    if (value == nullptr)
        return 0;
    char* end = nullptr;
    errno = 0;
    const long index = std::strtol(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || index < 0 ||
        index > dexinf::cuda::ScaledGemmOptions::kMaxHeuristicIndex) {
        throw std::runtime_error(name + " must be an integer in [0, 31]");
    }
    return static_cast<int>(index);
}

inline std::unique_ptr<dexinf::cuda::ScaledGemmPlan>
CreatePlan(dexinf::cuda::CublasLtHandle& handle, int rows, int columns, int inner, bool fp4,
           const void* input_scale, const void* weight_scale,
           const float* device_alpha_beta = nullptr) {
    const dexinf::cuda::ScaledGemmShape shape{rows, columns, inner};
    const dexinf::cuda::ScaledGemmBindings bindings{input_scale, weight_scale, device_alpha_beta};
    dexinf::cuda::ScaledGemmOptions options;
    options.format = fp4 ? dexinf::cuda::ScaledGemmFormat::kNvfp4E2M1Block16Scale
                         : dexinf::cuda::ScaledGemmFormat::kFp8E4M3TensorScale;
    if (device_alpha_beta != nullptr) {
        options.scalars = dexinf::cuda::ScaledGemmScalars::kDeviceAlphaBeta;
    }
    options.heuristic_index = EnvironmentHeuristic(rows, columns, inner, fp4);
    std::string error;
    auto plan = dexinf::cuda::ScaledGemmPlan::Create(handle, shape, bindings, options, &error);
    if (plan == nullptr)
        throw std::runtime_error(error);
    return plan;
}

inline void Run(dexinf::cuda::ScaledGemmPlan& plan, const void* input, const void* weight,
                void* output, cudaStream_t stream) {
    std::string error;
    if (!plan.Run(input, weight, output, stream, &error)) {
        throw std::runtime_error(error);
    }
}

} // namespace pi05::scaled_gemm

// Shared PI0.5 projection dispatch. The FP8 build reuses the model-neutral CUDA
// scaled GEMM plan; PI0.5 retains its own dimensions, norms and RoPE semantics.
#pragma once

#if defined(PI05_THOR_INT8)
#include "int8.cuh"
#elif defined(PI05_THOR_NVFP4)
#include "nvfp4.cuh"
#else

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef PI05_THOR_FP8
#include "scaled_gemm.cuh"
#include <cuda_fp8.h>
#include <cub/block/block_reduce.cuh>
#endif

// Queried before stage construction, so a bundle cannot silently mislabel
// FP8 libraries as BF16 (or load a mixture of the two builds).
extern "C" int pi05_native_precision() {
#ifdef PI05_THOR_FP8
    return 1;
#else
    return 0;
#endif
}

namespace pi05 {
inline void Check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

#ifdef PI05_THOR_FP8
namespace detail {
struct Maximum {
    __device__ float operator()(float a, float b) const {
        return fmaxf(a, b);
    }
};
constexpr int kReductionBlocks = 256;

// Two-pass tensor quantization follows the Thor DM05 amax -> pack path.
// Each block owns its partial: no memset, atomics, or separate scale launch.
__global__ void Amax(const __nv_bfloat16* input, int count, float* partials) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage temporary;
    float value = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        value = fmaxf(value, fabsf(__bfloat162float(input[i])));
    value = Reduce(temporary).Reduce(value, Maximum{});
    if (threadIdx.x == 0)
        partials[blockIdx.x] = value;
}

__device__ float BlockScale(float value) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage temporary;
    __shared__ float result;
    value = Reduce(temporary).Reduce(value, Maximum{});
    if (threadIdx.x == 0)
        result = fmaxf(value / 448.0f, 1.0e-12f);
    __syncthreads();
    return result;
}

__global__ void PackFromPartials(const __nv_bfloat16* input, int count, int padded_count,
                                 const float* partials, float* scale, __nv_fp8_e4m3* output) {
    const float dequant = BlockScale(partials[threadIdx.x]);
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *scale = dequant;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < padded_count;
         i += gridDim.x * blockDim.x)
        output[i] = __nv_fp8_e4m3(i < count ? __bfloat162float(input[i]) / dequant : 0.0f);
}

// M=10 expert inputs fit in one CTA. Reduce and pack them in one launch.
__global__ void SmallQuantize(const __nv_bfloat16* input, int count, int padded_count, float* scale,
                              __nv_fp8_e4m3* output) {
    float maximum = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        maximum = fmaxf(maximum, fabsf(__bfloat162float(input[i])));
    const float dequant = BlockScale(maximum);
    if (threadIdx.x == 0)
        *scale = dequant;
    for (int i = threadIdx.x; i < padded_count; i += blockDim.x)
        output[i] = __nv_fp8_e4m3(i < count ? __bfloat162float(input[i]) / dequant : 0.0f);
}

// Preserve both BF16 rounding boundaries of Pi05 GEGLU, while producing
// the amax partials for the down projection in the same pass.
__global__ void GeluAmax(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* mixed,
                         int count, float* partials) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage temporary;
    float maximum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float x = __bfloat162float(gate[i]);
        const float cube = x * x * x;
        const float argument = 0.7978845608028654f * (x + 0.044715f * cube);
        const auto activated = __float2bfloat16_rn(0.5f * x * (1.0f + tanhf(argument)));
        const auto value =
            __float2bfloat16_rn(__fmul_rn(__bfloat162float(activated), __bfloat162float(up[i])));
        mixed[i] = value;
        maximum = fmaxf(maximum, fabsf(__bfloat162float(value)));
    }
    maximum = Reduce(temporary).Reduce(maximum, Maximum{});
    if (threadIdx.x == 0)
        partials[blockIdx.x] = maximum;
}

inline void Quantize(const __nv_bfloat16* input, int count, int padded_count, float* partials,
                     float* scale, __nv_fp8_e4m3* output, cudaStream_t stream) {
    if (count <= 16384) {
        SmallQuantize<<<1, 256, 0, stream>>>(input, count, padded_count, scale, output);
    } else {
        Amax<<<kReductionBlocks, 256, 0, stream>>>(input, count, partials);
        PackFromPartials<<<256, 256, 0, stream>>>(input, count, padded_count, partials, scale,
                                                  output);
    }
    Check(cudaGetLastError());
}

struct Activation {
    __nv_fp8_e4m3* input = nullptr;
    float *scale = nullptr, *partials = nullptr;
    ~Activation() {
        cudaFree(input);
        cudaFree(scale);
        cudaFree(partials);
    }
};

struct Projection {
    int rows = 0, columns = 0, inner = 0, padded_rows = 0;
    __nv_fp8_e4m3* weight = nullptr;
    __nv_bfloat16* output = nullptr;
    float* weight_scale = nullptr;
    std::shared_ptr<Activation> activation;
    std::unique_ptr<dexinf::cuda::ScaledGemmPlan> plan;
    ~Projection() {
        plan.reset();
        cudaFree(weight);
        cudaFree(output);
        cudaFree(weight_scale);
    }
};
} // namespace detail
#endif

// One set per existing stage handle. Calls (including graph replay) must be
// serialized, exactly as for the stage's other scratch buffers. All allocation,
// weight packing and algorithm selection finish in Add(), before capture.
class LinearSet {
  public:
    LinearSet() {
#ifdef PI05_THOR_FP8
        const char* value = std::getenv("PI05_PORT_NO_COPY");
        no_copy_ = value && value[0] == '1' && value[1] == '\0';
#endif
    }

    bool NoCopyEnabled() const noexcept {
#ifdef PI05_THOR_FP8
        return no_copy_;
#else
        return false;
#endif
    }

    // Only stage-internal consumers may borrow this padded output. Public ABI
    // buffers still contain exactly rows*columns elements and must be copied.
    // Resolve once after Add(); this pointer stays valid for the stage lifetime.
    __nv_bfloat16* InternalOutput(const __nv_bfloat16* weight,
                                  __nv_bfloat16* fallback) const noexcept {
#ifdef PI05_THOR_FP8
        if (no_copy_) {
            const auto found = projections_.find(weight);
            if (found != projections_.end())
                return found->second->output;
        }
#endif
        return fallback;
    }

    bool Add(const __nv_bfloat16* weight, int rows, int columns, int inner, cudaStream_t stream,
             char* error, size_t capacity) {
        try {
#ifdef PI05_THOR_FP8
            if (!context_) {
                int device;
                cudaDeviceProp properties{};
                Check(cudaGetDevice(&device));
                Check(cudaGetDeviceProperties(&properties, device));
                if (properties.major != 11 || properties.minor != 0)
                    throw std::runtime_error("PI0.5 Thor FP8 requires an sm_110 GPU");
                std::string message;
                context_ = dexinf::cuda::CublasLtHandle::Create(64 * 1024 * 1024, &message);
                if (!context_)
                    throw std::runtime_error(message);
            }
            auto projection = std::make_unique<detail::Projection>();
            auto& p = *projection;
            p.rows = rows;
            p.columns = columns;
            p.inner = inner;
            p.padded_rows = (rows + 15) / 16 * 16;
            Check(cudaMalloc(&p.weight, columns * inner * sizeof(__nv_fp8_e4m3)));
            // Q/K/V and gate/up share one packed input and one device scale. The
            // caller explicitly packs the first projection on every request/replay.
            const auto key =
                (static_cast<unsigned long long>(rows) << 32) | static_cast<unsigned int>(inner);
            auto& activation = activations_[key];
            if (!activation) {
                activation = std::make_shared<detail::Activation>();
                Check(
                    cudaMalloc(&activation->input, p.padded_rows * inner * sizeof(__nv_fp8_e4m3)));
                Check(cudaMalloc(&activation->scale, sizeof(float)));
                Check(cudaMalloc(&activation->partials, detail::kReductionBlocks * sizeof(float)));
            }
            p.activation = activation;
            Check(cudaMalloc(&p.output, p.padded_rows * columns * sizeof(__nv_bfloat16)));
            Check(cudaMalloc(&p.weight_scale, sizeof(float)));
            detail::Quantize(weight, columns * inner, columns * inner, activation->partials,
                             p.weight_scale, p.weight, stream);
            // Initialize the input scale before constructing descriptors.
            const float one = 1.0f;
            Check(cudaMemcpyAsync(activation->scale, &one, sizeof(one), cudaMemcpyHostToDevice,
                                  stream));
            Check(cudaStreamSynchronize(stream));
            p.plan = scaled_gemm::CreatePlan(*context_, p.padded_rows, columns, inner, false,
                                             activation->scale, p.weight_scale);
            projections_.emplace(weight, std::move(projection));
#endif
            return true;
        } catch (const std::exception& exception) {
            if (error && capacity)
                std::snprintf(error, capacity, "%s", exception.what());
            return false;
        }
    }

    bool Run(cublasHandle_t blas, const void* input, const __nv_bfloat16* weight, void* output,
             int rows, int columns, int inner, char* error, size_t capacity, bool quantize = true) {
        try {
#ifdef PI05_THOR_FP8
            auto& p = *projections_.at(weight);
            if (p.rows != rows || p.columns != columns || p.inner != inner)
                throw std::runtime_error("PI0.5 FP8 projection geometry differs");
            cudaStream_t stream;
            const auto status = cublasGetStream(blas, &stream);
            if (status != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error(cublasGetStatusString(status));
            auto& a = *p.activation;
            if (quantize)
                detail::Quantize(static_cast<const __nv_bfloat16*>(input), rows * inner,
                                 p.padded_rows * inner, a.partials, a.scale, a.input, stream);
            scaled_gemm::Run(*p.plan, a.input, p.weight, p.output, stream);
            if (!no_copy_ || output != p.output)
                Check(cudaMemcpyAsync(output, p.output, rows * columns * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToDevice, stream));
#else
            constexpr float alpha = 1.0f, beta = 0.0f;
            const auto status = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, columns, rows, inner,
                                             &alpha, weight, CUDA_R_16BF, inner, input, CUDA_R_16BF,
                                             inner, &beta, output, CUDA_R_16BF, columns,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (status != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error(cublasGetStatusString(status));
#endif
            return true;
        } catch (const std::exception& exception) {
            if (error && capacity)
                std::snprintf(error, capacity, "%s", exception.what());
            return false;
        }
    }

#ifdef PI05_THOR_FP8
    bool Gelu(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* mixed,
              const __nv_bfloat16* down_weight, cudaStream_t stream, char* error, size_t capacity) {
        try {
            auto& p = *projections_.at(down_weight);
            auto& a = *p.activation;
            detail::GeluAmax<<<detail::kReductionBlocks, 256, 0, stream>>>(
                gate, up, mixed, p.rows * p.inner, a.partials);
            detail::PackFromPartials<<<256, 256, 0, stream>>>(
                mixed, p.rows * p.inner, p.padded_rows * p.inner, a.partials, a.scale, a.input);
            Check(cudaGetLastError());
            return true;
        } catch (const std::exception& exception) {
            if (error && capacity)
                std::snprintf(error, capacity, "%s", exception.what());
            return false;
        }
    }
#endif

  private:
#ifdef PI05_THOR_FP8
    bool no_copy_ = false;
    // Destruction order matters: plans refer to the shared context.
    std::unique_ptr<dexinf::cuda::CublasLtHandle> context_;
    std::unordered_map<unsigned long long, std::shared_ptr<detail::Activation>> activations_;
    std::unordered_map<const __nv_bfloat16*, std::unique_ptr<detail::Projection>> projections_;
#endif
};
} // namespace pi05

#endif // quantization backend

// PI0.5 NVFP4 block scaling with the model-neutral CUDA scaled GEMM plan.
// Activation global ranges are refreshed on device for every request/replay.
#pragma once
#include "scaled_gemm.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cub/block/block_reduce.cuh>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>

extern "C" int pi05_native_precision() {
    return 3;
}
namespace pi05 {
inline void Check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
namespace fp4_detail {
struct Maximum {
    __device__ float operator()(float a, float b) const {
        return fmaxf(a, b);
    }
};
__device__ __forceinline__ __nv_bfloat16 Gelu(__nv_bfloat16 gate, __nv_bfloat16 up) {
    const float x = __bfloat162float(gate);
    const float cube = x * x * x;
    const float arg = 0.7978845608028654f * (x + 0.044715f * cube);
    const auto activated = __float2bfloat16_rn(0.5f * x * (1.f + tanhf(arg)));
    return __float2bfloat16_rn(__fmul_rn(__bfloat162float(activated), __bfloat162float(up)));
}
template <bool Fused>
__global__ void Amax(const __nv_bfloat16* input, const __nv_bfloat16* up, __nv_bfloat16* mixed,
                     int count, float* partial) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage temp;
    float amax = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const auto value = Fused ? Gelu(input[i], up[i]) : input[i];
        if constexpr (Fused)
            mixed[i] = value;
        amax = fmaxf(amax, fabsf(__bfloat162float(value)));
    }
    amax = Reduce(temp).Reduce(amax, Maximum{});
    if (threadIdx.x == 0)
        partial[blockIdx.x] = amax;
}
__global__ void GlobalScale(const float* partial, float* global) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage temp;
    const float value = Reduce(temp).Reduce(partial[threadIdx.x], Maximum{});
    if (threadIdx.x == 0)
        *global = fmaxf(__fdiv_rn(value, 448.f * 6.f), 1.e-12f);
}
__device__ int ScaleOffset(int row, int block, int columns) {
    return 512 * ((row / 128) * ((columns + 3) / 4) + block / 4) + (row % 32) * 16 +
           ((row % 128) / 32) * 4 + block % 4;
}
__device__ unsigned char Code(float value) {
    const float mag = fabsf(value);
    // Same explicit midpoint rule as the retained DM05 NVFP4 packer.
    return (mag >= .25f) + (mag >= .75f) + (mag >= 1.25f) + (mag >= 1.75f) + (mag >= 2.5f) +
           (mag >= 3.5f) + (mag >= 5.f) + (value < 0.f ? 8 : 0);
}
template <bool Fused = false>
__global__ void Pack(const __nv_bfloat16* input, const __nv_bfloat16* up, unsigned char* output,
                     __nv_fp8_e4m3* scales, const float* global, int rows, int padded, int inner) {
    // Eight lanes pack one contiguous 16-value block. Each warp owns four.
    for (int pair = blockIdx.x * blockDim.x + threadIdx.x; pair < padded * inner / 2;
         pair += gridDim.x * blockDim.x) {
        const int first = pair * 2;
        float a = first < rows * inner ? __bfloat162float(input[first]) : 0.f;
        float b = first + 1 < rows * inner ? __bfloat162float(input[first + 1]) : 0.f;
        if constexpr (Fused) {
            a = first < rows * inner ? __bfloat162float(Gelu(input[first], up[first])) : 0.f;
            b = first + 1 < rows * inner ? __bfloat162float(Gelu(input[first + 1], up[first + 1]))
                                         : 0.f;
        }
        float amax = fmaxf(fabsf(a), fabsf(b));
        for (int offset = 4; offset; offset >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 8));
        const __nv_fp8_e4m3 scale(fminf(448.f, __fdiv_rn(amax, __fmul_rn(6.f, *global))));
        const float dequant = __fmul_rn(float(scale), *global);
        const int row = first / inner, block = (first % inner) / 16;
        if ((threadIdx.x & 7) == 0)
            scales[ScaleOffset(row, block, inner / 16)] = scale;
        // Quantizer midpoint decisions must not depend on --use_fast_math's
        // reciprocal approximation, especially for BF16's discrete values.
        output[pair] = Code(dequant > 0.f ? __fdiv_rn(a, dequant) : 0.f) |
                       (Code(dequant > 0.f ? __fdiv_rn(b, dequant) : 0.f) << 4);
    }
}
// Contiguous vector loads preserve the scalar packer's BF16 and round-to-nearest
// boundaries. A subgroup owns exactly one 16-value scaling block.
template <bool Fused, int Inner>
__global__ void PackVector(const __nv_bfloat16* __restrict__ input,
                           const __nv_bfloat16* __restrict__ up, unsigned char* __restrict__ output,
                           __nv_fp8_e4m3* __restrict__ scales, const float* __restrict__ global,
                           int rows, int padded) {
    constexpr int Values = 8;
    constexpr int group = 16 / Values;
    using Load = uint4;
    const float global_scale = *global;
    const float denominator = __fmul_rn(6.f, global_scale);
    for (int vector = blockIdx.x * blockDim.x + threadIdx.x; vector < padded * Inner / Values;
         vector += gridDim.x * blockDim.x) {
        const int first = vector * Values;
        float values[Values];
        float amax = 0.f;
        Load input_bits{}, up_bits{};
        if (first < rows * Inner) {
            input_bits = reinterpret_cast<const Load*>(input)[vector];
            if constexpr (Fused)
                up_bits = reinterpret_cast<const Load*>(up)[vector];
        }
        const auto* in = reinterpret_cast<const __nv_bfloat16*>(&input_bits);
        const auto* u = reinterpret_cast<const __nv_bfloat16*>(&up_bits);
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            values[i] = __bfloat162float(Fused ? Gelu(in[i], u[i]) : in[i]);
            amax = fmaxf(amax, fabsf(values[i]));
        }
#pragma unroll
        for (int offset = group / 2; offset; offset >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, group));
        const __nv_fp8_e4m3 scale(fminf(448.f, __fdiv_rn(amax, denominator)));
        const float dequant = __fmul_rn(float(scale), global_scale);
        if ((threadIdx.x & (group - 1)) == 0)
            scales[ScaleOffset(first / Inner, (first % Inner) / 16, Inner / 16)] = scale;
        unsigned int packed = 0;
#pragma unroll
        for (int i = 0; i < Values; ++i)
            packed |= unsigned(Code(dequant > 0.f ? __fdiv_rn(values[i], dequant) : 0.f))
                      << (i * 4);
        reinterpret_cast<unsigned int*>(output)[vector] = packed;
    }
}
template <bool Fused>
inline void PackFixed(const __nv_bfloat16* input, const __nv_bfloat16* up, unsigned char* output,
                      __nv_fp8_e4m3* scales, const float* global, int rows, int padded, int inner,
                      cudaStream_t stream) {
    const bool aligned = (reinterpret_cast<uintptr_t>(input) & 15) == 0 &&
                         (!Fused || (reinterpret_cast<uintptr_t>(up) & 15) == 0) &&
                         (reinterpret_cast<uintptr_t>(output) & 3) == 0;
    if (aligned && inner == 2048) {
        PackVector<Fused, 2048>
            <<<512, 256, 0, stream>>>(input, up, output, scales, global, rows, padded);
    } else if (aligned && inner == 16384) {
        PackVector<Fused, 16384>
            <<<1024, 256, 0, stream>>>(input, up, output, scales, global, rows, padded);
    } else {
        Pack<Fused>
            <<<1024, 256, 0, stream>>>(input, up, output, scales, global, rows, padded, inner);
    }
}
__global__ void Alpha(const float* input, const float* weight, float* alpha_beta) {
    alpha_beta[0] = *input * *weight;
    alpha_beta[1] = 0.f;
}
__global__ void NormPack(const __nv_bfloat16* input, const float* weight, unsigned char* output,
                         __nv_fp8_e4m3* scales, const float* global, int rows) {
    constexpr int width = 2048;
    const int row = blockIdx.x, lane = threadIdx.x;
    __shared__ float partial[256];
    float sum = 0.f;
    for (int col = lane; col < width; col += 256) {
        const float x = row < rows ? __bfloat162float(input[row * width + col]) : 0.f;
        sum = __fadd_rn(sum, __fmul_rn(x, x));
    }
    partial[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (lane < offset)
            partial[lane] = __fadd_rn(partial[lane], partial[lane + offset]);
        __syncthreads();
    }
    const float inverse = rsqrtf(__fadd_rn(__fmul_rn(partial[0], 1.f / width), 1.e-6f));
    for (int col = lane * 2; col < width; col += 512) {
        float a = 0.f, b = 0.f;
        if (row < rows) {
            a = __bfloat162float(__float2bfloat16_rn(
                __fmul_rn(__fmul_rn(__bfloat162float(input[row * width + col]), inverse),
                          __fadd_rn(1.f, weight[col]))));
            b = __bfloat162float(__float2bfloat16_rn(
                __fmul_rn(__fmul_rn(__bfloat162float(input[row * width + col + 1]), inverse),
                          __fadd_rn(1.f, weight[col + 1]))));
        }
        float amax = fmaxf(fabsf(a), fabsf(b));
        for (int offset = 4; offset; offset >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 8));
        const __nv_fp8_e4m3 scale(fminf(448.f, __fdiv_rn(amax, __fmul_rn(6.f, *global))));
        const float dequant = __fmul_rn(float(scale), *global);
        if ((lane & 7) == 0)
            scales[ScaleOffset(row, col / 16, width / 16)] = scale;
        output[(row * width + col) / 2] = Code(dequant > 0.f ? __fdiv_rn(a, dequant) : 0.f) |
                                          (Code(dequant > 0.f ? __fdiv_rn(b, dequant) : 0.f) << 4);
    }
}
// Retain the exact offset-128/64/32/16/... reduction tree while finishing the
// final warp without whole-block barriers.
__global__ void NormPackWarp(const __nv_bfloat16* input, const float* weight, unsigned char* output,
                             __nv_fp8_e4m3* scales, const float* global, int rows) {
    constexpr int width = 2048;
    const int row = blockIdx.x, lane = threadIdx.x;
    __shared__ float partial[256];
    float sum = 0.f;
    for (int col = lane; col < width; col += 256) {
        const float x = row < rows ? __bfloat162float(input[row * width + col]) : 0.f;
        sum = __fadd_rn(sum, __fmul_rn(x, x));
    }
    partial[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset >= 32; offset >>= 1) {
        if (lane < offset)
            partial[lane] = __fadd_rn(partial[lane], partial[lane + offset]);
        __syncthreads();
    }
    if (lane < 32) {
        sum = partial[lane];
        for (int offset = 16; offset; offset >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
        if (lane == 0)
            partial[0] = sum;
    }
    __syncthreads();
    const float inverse = rsqrtf(__fadd_rn(__fmul_rn(partial[0], 1.f / width), 1.e-6f));
    const float global_scale = *global;
    const float denominator = __fmul_rn(6.f, global_scale);
    for (int col = lane * 2; col < width; col += 512) {
        float a = 0.f, b = 0.f;
        if (row < rows) {
            const auto pair = reinterpret_cast<const __nv_bfloat162*>(input + row * width)[col / 2];
            const auto values = __bfloat1622float2(pair);
            a = __bfloat162float(__float2bfloat16_rn(
                __fmul_rn(__fmul_rn(values.x, inverse), __fadd_rn(1.f, weight[col]))));
            b = __bfloat162float(__float2bfloat16_rn(
                __fmul_rn(__fmul_rn(values.y, inverse), __fadd_rn(1.f, weight[col + 1]))));
        }
        float amax = fmaxf(fabsf(a), fabsf(b));
        for (int offset = 4; offset; offset >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 8));
        const __nv_fp8_e4m3 scale(fminf(448.f, __fdiv_rn(amax, denominator)));
        const float dequant = __fmul_rn(float(scale), global_scale);
        if ((lane & 7) == 0)
            scales[ScaleOffset(row, col / 16, width / 16)] = scale;
        output[(row * width + col) / 2] = Code(dequant > 0.f ? __fdiv_rn(a, dequant) : 0.f) |
                                          (Code(dequant > 0.f ? __fdiv_rn(b, dequant) : 0.f) << 4);
    }
}
inline void NormPackFixed(const __nv_bfloat16* input, const float* weight, unsigned char* output,
                          __nv_fp8_e4m3* scales, const float* global, int rows, int padded,
                          cudaStream_t stream) {
    // The stage ABI accepts BF16 views aligned to two bytes. Only use paired
    // BF16 loads when the input pointer also satisfies their four-byte alignment.
    if ((reinterpret_cast<uintptr_t>(input) & 3) == 0) {
        NormPackWarp<<<padded, 256, 0, stream>>>(input, weight, output, scales, global, rows);
    } else {
        NormPack<<<padded, 256, 0, stream>>>(input, weight, output, scales, global, rows);
    }
}
struct Matrix {
    unsigned char* data = nullptr;
    __nv_fp8_e4m3* scales = nullptr;
    float *global = nullptr, *partial = nullptr;
    int rows = 0, padded = 0, inner = 0;
    bool fixed = false;
    Matrix(int m, int k) : rows(m), padded((m + 15) / 16 * 16), inner(k) {
        Check(cudaMalloc(&data, padded * inner / 2));
        const size_t scale_bytes = ((padded + 127) / 128) * 128 * ((inner / 16 + 3) / 4) * 4;
        Check(cudaMalloc(&scales, scale_bytes));
        Check(cudaMemset(scales, 0, scale_bytes));
        Check(cudaMalloc(&global, sizeof(float)));
        Check(cudaMalloc(&partial, 256 * sizeof(float)));
    }
    ~Matrix() {
        cudaFree(data);
        cudaFree(scales);
        cudaFree(global);
        cudaFree(partial);
    }
    void Pack(const __nv_bfloat16* input, cudaStream_t stream, bool reduce = true) {
        if (reduce && !fixed)
            Amax<false><<<256, 256, 0, stream>>>(input, nullptr, nullptr, rows * inner, partial);
        if (!fixed)
            GlobalScale<<<1, 256, 0, stream>>>(partial, global);
        if (fixed) {
            PackFixed<false>(input, nullptr, data, scales, global, rows, padded, inner, stream);
        } else {
            fp4_detail::Pack<false><<<1024, 256, 0, stream>>>(input, nullptr, data, scales, global,
                                                              rows, padded, inner);
        }
        Check(cudaGetLastError());
    }
};
struct Projection {
    std::unique_ptr<Matrix> weight;
    std::shared_ptr<Matrix> input;
    __nv_bfloat16* output = nullptr;
    float* alpha_beta = nullptr;
    std::unique_ptr<dexinf::cuda::ScaledGemmPlan> plan;
    ~Projection() {
        cudaFree(output);
        cudaFree(alpha_beta);
    }
};
} // namespace fp4_detail

class LinearSet {
  public:
    LinearSet() {
        const char* value = std::getenv("PI05_PORT_NO_COPY");
        no_copy_ = value && value[0] == '1' && value[1] == '\0';
    }

    bool NoCopyEnabled() const noexcept {
        return no_copy_;
    }

    // The caller must consume only logical rows from the owned padded buffer.
    // Aligned geometries already write directly to the original stage buffer.
    __nv_bfloat16* InternalOutput(const __nv_bfloat16* weight,
                                  __nv_bfloat16* fallback) const noexcept {
        if (no_copy_) {
            const auto found = projections_.find(weight);
            if (found != projections_.end() && found->second->output)
                return found->second->output;
        }
        return fallback;
    }

    bool Add(const __nv_bfloat16* weight, int rows, int columns, int inner, cudaStream_t stream,
             char* error, size_t capacity) {
        try {
            if (!context_) {
                std::string message;
                context_ = dexinf::cuda::CublasLtHandle::Create(64 * 1024 * 1024, &message);
                if (!context_)
                    throw std::runtime_error(message);
            }
            auto& input = inputs_[inner];
            if (!input)
                input = std::make_shared<fp4_detail::Matrix>(rows, inner);
            auto p = std::make_unique<fp4_detail::Projection>();
            p->input = input;
            p->weight = std::make_unique<fp4_detail::Matrix>(columns, inner);
            p->weight->Pack(weight, stream);
            if (input->padded != rows)
                Check(cudaMalloc(&p->output, input->padded * columns * sizeof(__nv_bfloat16)));
            Check(cudaMalloc(&p->alpha_beta, 2 * sizeof(float)));
            Check(cudaStreamSynchronize(stream));
            p->plan = scaled_gemm::CreatePlan(*context_, input->padded, columns, inner, true,
                                              input->scales, p->weight->scales, p->alpha_beta);
            projections_[weight] = std::move(p);
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool Run(cublasHandle_t blas, const void* input, const __nv_bfloat16* weight, void* output,
             int rows, int columns, int inner, char* error, size_t capacity, bool quantize = true) {
        try {
            auto& p = *projections_.at(weight);
            if (rows != p.input->rows || inner != p.input->inner || columns != p.weight->rows)
                throw std::runtime_error("Pi05 NVFP4 projection shape differs");
            cudaStream_t stream;
            if (cublasGetStream(blas, &stream) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("Pi05 NVFP4 stream lookup failed");
            if (quantize)
                p.input->Pack(static_cast<const __nv_bfloat16*>(input), stream);
            fp4_detail::Alpha<<<1, 1, 0, stream>>>(p.input->global, p.weight->global, p.alpha_beta);
            scaled_gemm::Run(*p.plan, p.input->data, p.weight->data, p.output ? p.output : output,
                             stream);
            if (p.output && (!no_copy_ || output != p.output))
                Check(cudaMemcpyAsync(output, p.output, rows * columns * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToDevice, stream));
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool Gelu(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* mixed,
              const __nv_bfloat16* down, cudaStream_t stream, char* error, size_t capacity) {
        try {
            auto& m = *projections_.at(down)->input;
            if (m.fixed) {
                fp4_detail::PackFixed<true>(gate, up, m.data, m.scales, m.global, m.rows, m.padded,
                                            m.inner, stream);
                Check(cudaGetLastError());
                return true;
            }
            fp4_detail::Amax<true>
                <<<256, 256, 0, stream>>>(gate, up, mixed, m.rows * m.inner, m.partial);
            m.Pack(mixed, stream, false);
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool Scales(const __nv_bfloat16* gate, const __nv_bfloat16* down, float* scales, bool set,
                char* error, size_t capacity) {
        try {
            const __nv_bfloat16* keys[] = {gate, down};
            for (int i = 0; i < 2; ++i) {
                auto& matrix = *projections_.at(keys[i])->input;
                if (set && (!std::isfinite(scales[i]) || scales[i] <= 0.f))
                    throw std::runtime_error(
                        "Pi05 NVFP4 calibrated scales must be positive and finite");
                if (set) {
                    Check(cudaMemcpy(matrix.global, scales + i, sizeof(float),
                                     cudaMemcpyHostToDevice));
                    matrix.fixed = true;
                } else {
                    Check(cudaMemcpy(scales + i, matrix.global, sizeof(float),
                                     cudaMemcpyDeviceToHost));
                }
            }
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool NormalizePack(const __nv_bfloat16* input, const float* norm_weight,
                       const __nv_bfloat16* gate_weight, cudaStream_t stream, char* error,
                       size_t capacity) {
        try {
            auto& matrix = *projections_.at(gate_weight)->input;
            if (!matrix.fixed || matrix.inner != 2048 || !norm_weight)
                throw std::runtime_error(
                    "Pi05 fused RMS/NVFP4 needs calibrated ranges and norm weights");
            fp4_detail::NormPackFixed(input, norm_weight, matrix.data, matrix.scales, matrix.global,
                                      matrix.rows, matrix.padded, stream);
            Check(cudaGetLastError());
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }

  private:
    bool no_copy_ = false;
    std::unique_ptr<dexinf::cuda::CublasLtHandle> context_;
    std::unordered_map<int, std::shared_ptr<fp4_detail::Matrix>> inputs_;
    std::unordered_map<const __nv_bfloat16*, std::unique_ptr<fp4_detail::Projection>> projections_;
};
} // namespace pi05

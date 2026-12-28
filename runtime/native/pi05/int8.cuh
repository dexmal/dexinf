// Thor M10 INT8 MMA dispatch adapted from the DM05 Thor backend.
#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <unordered_map>

int dm05_w8a8_linear_m10_int8(const void*, const void*, const void*, const void*, void*, int, int,
                              int, int, cudaStream_t);
int dm05_w8a8_geglu_ffn_m10_int8(const void*, const void*, const void*, const void*, const void*,
                                 const void*, void*, void*, void*, int, int, int, int, int,
                                 cudaStream_t);

extern "C" int pi05_native_precision() {
    return 2;
}

namespace pi05 {
inline void Check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
namespace int8_detail {
struct Maximum {
    __device__ float operator()(float a, float b) const {
        return fmaxf(a, b);
    }
};
__global__ void Pack(const __nv_bfloat16* input, signed char* output, float* scales, int groups,
                     int width) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage temp;
    __shared__ float scale;
    const int group = blockIdx.x;
    if (group >= groups)
        return;
    float amax = 0;
    for (int col = threadIdx.x; col < width; col += blockDim.x)
        amax = fmaxf(amax, fabsf(__bfloat162float(input[group * width + col])));
    amax = Reduce(temp).Reduce(amax, Maximum{});
    if (threadIdx.x == 0)
        scales[group] = scale = fmaxf(amax / 127.f, 1.e-8f);
    __syncthreads();
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = __bfloat162float(input[group * width + col]) / scale;
        output[group * width + col] = max(-127, min(127, __float2int_rn(value)));
    }
}
template <bool Residual = false>
__global__ void
AdaRmsPack(const __nv_bfloat16* input, const float* modulation, signed char* output, float* scales,
           __nv_bfloat16* gate, const __nv_bfloat16* projection = nullptr,
           const __nv_bfloat16* residual_gate = nullptr, __nv_bfloat16* residual_output = nullptr) {
    const int row = blockIdx.x, lane = threadIdx.x;
    __shared__ float partial[256];
    float sum = 0.f;
    float values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * 256, index = row * 1024 + col;
        auto value = input[index];
        if constexpr (Residual) {
            const auto product = __float2bfloat16_rn(__fmul_rn(
                __bfloat162float(projection[index]), __bfloat162float(residual_gate[col])));
            value =
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(value), __bfloat162float(product)));
            residual_output[index] = value;
        }
        values[i] = __bfloat162float(value);
        sum += values[i] * values[i];
    }
    partial[lane] = sum;
    __syncthreads();
    // Keep the reference AdaRMS reduction tree and BF16 affine boundary.
    for (int offset = 128; offset; offset >>= 1) {
        if (lane < offset)
            partial[lane] += partial[lane + offset];
        __syncthreads();
    }
    const float inverse = rsqrtf(__fadd_rn(partial[0] * (1.f / 1024.f), 1.e-6f));
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * 256;
        const float normalized = __fmul_rn(values[i], inverse);
        const float affine = __fmul_rn(normalized, __fadd_rn(1.f, modulation[col]));
        values[i] =
            __bfloat162float(__float2bfloat16_rn(__fadd_rn(affine, modulation[1024 + col])));
        amax = fmaxf(amax, fabsf(values[i]));
        if (row == 0)
            gate[col] = __float2bfloat16_rn(modulation[2048 + col]);
    }
    __syncthreads();
    partial[lane] = amax;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (lane < offset)
            partial[lane] = fmaxf(partial[lane], partial[lane + offset]);
        __syncthreads();
    }
    const float scale = fmaxf(partial[0] / 127.f, 1.e-8f);
    if (lane == 0)
        scales[row] = scale;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        output[row * 1024 + lane + i * 256] =
            max(-127, min(127, __float2int_rn(values[i] / scale)));
}
struct Activation {
    signed char* data = nullptr;
    float* scales = nullptr;
    int group = 0, stride = 0;
    ~Activation() {
        cudaFree(data);
        cudaFree(scales);
    }
};
struct Projection {
    signed char* weight = nullptr;
    float* scales = nullptr;
    int columns = 0, inner = 0;
    std::shared_ptr<Activation> activation;
    ~Projection() {
        cudaFree(weight);
        cudaFree(scales);
    }
};
struct Mlp {
    signed char *gate_up = nullptr, *hidden = nullptr;
    float *scales = nullptr, *hidden_scales = nullptr;
    ~Mlp() {
        cudaFree(gate_up);
        cudaFree(hidden);
        cudaFree(scales);
        cudaFree(hidden_scales);
    }
};
struct Qkv {
    signed char* weight = nullptr;
    float* scales = nullptr;
    __nv_bfloat16* output = nullptr;
    ~Qkv() {
        cudaFree(weight);
        cudaFree(scales);
        cudaFree(output);
    }
};
__global__ void SplitQkv(const __nv_bfloat16* packed, __nv_bfloat16* query, __nv_bfloat16* key,
                         __nv_bfloat16* value) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 10 * 2560)
        return;
    const int row = index / 2560, col = index % 2560;
    if (col < 2048)
        query[row * 2048 + col] = packed[index];
    else if (col < 2304)
        key[row * 256 + col - 2048] = packed[index];
    else
        value[row * 256 + col - 2304] = packed[index];
}
} // namespace int8_detail

class LinearSet {
  public:
    bool Add(const __nv_bfloat16* weight, int rows, int columns, int inner, cudaStream_t stream,
             char* error, size_t capacity) {
        try {
            if (rows != 10)
                throw std::runtime_error("Thor W8A8 requires M10");
            auto& a = activations_[inner];
            if (!a) {
                a = std::make_shared<int8_detail::Activation>();
                a->group = inner == 1024 ? inner : 64;
                a->stride = inner / a->group;
                Check(cudaMalloc(&a->data, rows * inner));
                Check(cudaMalloc(&a->scales, rows * a->stride * sizeof(float)));
            }
            auto p = std::make_unique<int8_detail::Projection>();
            p->columns = columns;
            p->inner = inner;
            p->activation = a;
            Check(cudaMalloc(&p->weight, columns * inner));
            Check(cudaMalloc(&p->scales, columns * sizeof(float)));
            int8_detail::Pack<<<columns, 256, 0, stream>>>(weight, p->weight, p->scales, columns,
                                                           inner);
            Check(cudaGetLastError());
            Check(cudaStreamSynchronize(stream));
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
            if (rows != 10 || columns != p.columns || inner != p.inner)
                throw std::runtime_error("Thor W8A8 shape differs");
            cudaStream_t stream;
            if (cublasGetStream(blas, &stream) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("Thor W8A8 stream lookup failed");
            auto& a = *p.activation;
            if (quantize)
                Pack(a, input, inner, stream);
            Check(static_cast<cudaError_t>(
                dm05_w8a8_linear_m10_int8(a.data, a.scales, p.weight, p.scales, output, columns,
                                          inner, a.stride, a.group, stream)));
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool PrepareMlp(const __nv_bfloat16* gate, const __nv_bfloat16* up, cudaStream_t stream,
                    char* error, size_t capacity) {
        try {
            auto& g = *projections_.at(gate);
            auto& u = *projections_.at(up);
            mlp_ = std::make_unique<int8_detail::Mlp>();
            Check(cudaMalloc(&mlp_->gate_up, 2 * g.columns * g.inner));
            Check(cudaMalloc(&mlp_->scales, 2 * g.columns * sizeof(float)));
            Check(cudaMalloc(&mlp_->hidden, 10 * g.columns));
            Check(cudaMalloc(&mlp_->hidden_scales, 10 * (g.columns / 64) * sizeof(float)));
            for (int i = 0; i < 2; ++i) {
                auto& p = i ? u : g;
                Check(cudaMemcpyAsync(mlp_->gate_up + i * g.columns * g.inner, p.weight,
                                      g.columns * g.inner, cudaMemcpyDeviceToDevice, stream));
                Check(cudaMemcpyAsync(mlp_->scales + i * g.columns, p.scales,
                                      g.columns * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            Check(cudaStreamSynchronize(stream));
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool PrepareQkv(const __nv_bfloat16* query, const __nv_bfloat16* key,
                    const __nv_bfloat16* value, cudaStream_t stream, char* error, size_t capacity) {
        try {
            qkv_ = std::make_unique<int8_detail::Qkv>();
            Check(cudaMalloc(&qkv_->weight, 2560 * 1024));
            Check(cudaMalloc(&qkv_->scales, 2560 * sizeof(float)));
            Check(cudaMalloc(&qkv_->output, 10 * 2560 * sizeof(__nv_bfloat16)));
            const __nv_bfloat16* keys[] = {query, key, value};
            int offset = 0;
            for (auto w : keys) {
                const auto& p = *projections_.at(w);
                Check(cudaMemcpyAsync(qkv_->weight + offset * 1024, p.weight, p.columns * 1024,
                                      cudaMemcpyDeviceToDevice, stream));
                Check(cudaMemcpyAsync(qkv_->scales + offset, p.scales, p.columns * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
                offset += p.columns;
            }
            Check(cudaStreamSynchronize(stream));
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool Qkv(const void* input, const __nv_bfloat16* query_weight, void* query, void* key,
             void* value, cudaStream_t stream, char* error, size_t capacity, bool quantize = true) {
        try {
            auto& a = *projections_.at(query_weight)->activation;
            if (quantize)
                Pack(a, input, 1024, stream);
            Check(static_cast<cudaError_t>(
                dm05_w8a8_linear_m10_int8(a.data, a.scales, qkv_->weight, qkv_->scales,
                                          qkv_->output, 2560, 1024, a.stride, a.group, stream)));
            int8_detail::SplitQkv<<<100, 256, 0, stream>>>(
                qkv_->output, static_cast<__nv_bfloat16*>(query), static_cast<__nv_bfloat16*>(key),
                static_cast<__nv_bfloat16*>(value));
            Check(cudaGetLastError());
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool Mlp(const void* input, const __nv_bfloat16* gate, const __nv_bfloat16* down, void* output,
             cudaStream_t stream, char* error, size_t capacity, bool quantize = true) {
        try {
            auto& g = *projections_.at(gate);
            auto& d = *projections_.at(down);
            auto& a = *g.activation;
            if (quantize)
                Pack(a, input, g.inner, stream);
            Check(static_cast<cudaError_t>(dm05_w8a8_geglu_ffn_m10_int8(
                a.data, a.scales, mlp_->gate_up, mlp_->scales, d.weight, d.scales, mlp_->hidden,
                mlp_->hidden_scales, output, g.columns, d.columns, g.inner, a.stride,
                g.columns / 64, stream)));
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool NormalizePack(const void* input, const void* modulation, void* gate,
                       const __nv_bfloat16* weight, cudaStream_t stream, char* error,
                       size_t capacity) {
        try {
            auto& a = *projections_.at(weight)->activation;
            int8_detail::AdaRmsPack<false><<<10, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input), static_cast<const float*>(modulation),
                a.data, a.scales, static_cast<__nv_bfloat16*>(gate));
            Check(cudaGetLastError());
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool NormalizeResidualPack(const void* residual, const void* projection,
                               const void* residual_gate, const void* modulation, void* hidden,
                               void* gate, const __nv_bfloat16* weight, cudaStream_t stream,
                               char* error, size_t capacity) {
        try {
            auto& a = *projections_.at(weight)->activation;
            int8_detail::AdaRmsPack<true><<<10, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(residual), static_cast<const float*>(modulation),
                a.data, a.scales, static_cast<__nv_bfloat16*>(gate),
                static_cast<const __nv_bfloat16*>(projection),
                static_cast<const __nv_bfloat16*>(residual_gate),
                static_cast<__nv_bfloat16*>(hidden));
            Check(cudaGetLastError());
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }
    bool RunPacked(const void* input, const void* scales, const __nv_bfloat16* weight, void* output,
                   cudaStream_t stream, char* error, size_t capacity) {
        try {
            auto& p = *projections_.at(weight);
            auto& a = *p.activation;
            Check(static_cast<cudaError_t>(
                dm05_w8a8_linear_m10_int8(input, scales, p.weight, p.scales, output, p.columns,
                                          p.inner, a.stride, a.group, stream)));
            return true;
        } catch (const std::exception& e) {
            std::snprintf(error, capacity, "%s", e.what());
            return false;
        }
    }

  private:
    void Pack(int8_detail::Activation& a, const void* input, int inner, cudaStream_t stream) {
        int8_detail::Pack<<<10 * a.stride, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input), a.data, a.scales, 10 * a.stride, a.group);
        Check(cudaGetLastError());
    }
    std::unordered_map<int, std::shared_ptr<int8_detail::Activation>> activations_;
    std::unordered_map<const __nv_bfloat16*, std::unique_ptr<int8_detail::Projection>> projections_;
    std::unique_ptr<int8_detail::Mlp> mlp_;
    std::unique_ptr<int8_detail::Qkv> qkv_;
};
} // namespace pi05

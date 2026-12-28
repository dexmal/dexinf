#include "vlm.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace dm1::vlm_cuda {
namespace {

using Bf16 = __nv_bfloat16;
constexpr int kWarp = 32;
constexpr unsigned kAllLanes = 0xffffffff;

template <int Width> __device__ float warp_sum(float x) {
    for (int distance = Width / 2; distance; distance /= 2) {
        x += __shfl_down_sync(kAllLanes, x, distance, Width);
    }
    return x;
}

__device__ float warp_max(float x) {
    for (int distance = kWarp / 2; distance; distance /= 2) {
        x = fmaxf(x, __shfl_down_sync(kAllLanes, x, distance));
    }
    return x;
}

template <int Threads> __device__ float block_sum(float x) {
    __shared__ float warp_values[Threads / kWarp];
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    x = warp_sum<kWarp>(x);
    if (lane == 0) {
        warp_values[warp] = x;
    }
    __syncthreads();
    x = threadIdx.x < Threads / kWarp ? warp_values[lane] : 0.0f;
    if (warp == 0) {
        x = warp_sum<kWarp>(x);
        if (lane == 0) {
            warp_values[0] = x;
        }
    }
    __syncthreads();
    return warp_values[0];
}

// Use the same reduction tree for one token and for each verification row.
// Shape-dependent rounding here can change the greedy continuation.
template <bool Add>
__global__ void decode_norm(float4* input, const float4* weight, Bf16* out, const Bf16* delta) {
    constexpr int threads = 2560 / 4;
    const int t = threadIdx.x;
    const int index = blockIdx.x * threads + t;
    auto x = input[index];
    if constexpr (Add) {
        x.x += __bfloat162float(delta[4 * index]);
        x.y += __bfloat162float(delta[4 * index + 1]);
        x.z += __bfloat162float(delta[4 * index + 2]);
        x.w += __bfloat162float(delta[4 * index + 3]);
        input[index] = x;
    }
    const auto w = weight[t];
    float sq = fmaf(x.y, x.y, x.x * x.x);
    sq = fmaf(x.z, x.z, sq);
    sq = fmaf(x.w, x.w, sq);
    const float inv = rsqrtf(block_sum<threads>(sq) / 2560.0f + 1e-6f);
    out[4 * index] = __float2bfloat16_rn(x.x * inv * w.x);
    out[4 * index + 1] = __float2bfloat16_rn(x.y * inv * w.y);
    out[4 * index + 2] = __float2bfloat16_rn(x.z * inv * w.z);
    out[4 * index + 3] = __float2bfloat16_rn(x.w * inv * w.w);
}

// TP decode reduces two strided float2 pairs per thread after the BF16
// collective. The embedding and TP1 paths use consecutive float4 elements.
template <int Ranks>
__global__ void tp_add_norm(float2* input, const float2* weight, Bf16* out, const Bf16* delta) {
    constexpr int threads = 640;
    const int t = threadIdx.x;
    const int first = blockIdx.x * 2 * threads + t;
    float2 x[2];
    float sq = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int i = first + j * threads;
        x[j] = input[i];
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(delta);
        float2 d = __bfloat1622float2(pairs[i]);
        if constexpr (Ranks > 1) {
            // Round only once, after accumulation in rank order. A BF16
            // tree reduction can change the next token even for a cold prompt.
#pragma unroll
            for (int r = 1; r < Ranks; ++r) {
                auto v = __bfloat1622float2(pairs[i + r * gridDim.x * Rank::kPairs]);
                d.x += v.x;
                d.y += v.y;
            }
            d = __bfloat1622float2(__float22bfloat162_rn(d));
        }
        x[j].x += d.x;
        x[j].y += d.y;
        input[i] = x[j];
        sq += __fmaf_rn(x[j].x, x[j].x, __fmul_rn(x[j].y, x[j].y));
    }
    float inv = rsqrtf(block_sum<threads>(sq) / 2560.0f + 1e-6f);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int i = first + j * threads;
        auto w = weight[t + j * threads];
        out[2 * i] = __float2bfloat16_rn(x[j].x * inv * w.x);
        out[2 * i + 1] = __float2bfloat16_rn(x[j].y * inv * w.y);
    }
}

__device__ float sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

const Bf16* bf16(const Tensor& tensor) {
    return reinterpret_cast<const Bf16*>(tensor.const_data_ptr<at::BFloat16>());
}

Bf16* mutable_bf16(Tensor& tensor) {
    return reinterpret_cast<Bf16*>(tensor.mutable_data_ptr<at::BFloat16>());
}

cudaStream_t stream(const Tensor& tensor) {
    return c10::cuda::getCurrentCUDAStream(tensor.get_device());
}

template <typename Input> __device__ float bf16_weight(Input value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

template <> __device__ float bf16_weight(Bf16 value) {
    return __bfloat162float(value);
}

template <typename Input>
__global__ void quantize_rows(const Input* weight, int8_t* values, float* scales, int cols) {
    __shared__ float maxima[8];
    const int row = blockIdx.x;
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const auto* source = weight + static_cast<int64_t>(row) * cols;
    auto* dest = values + static_cast<int64_t>(row) * cols;
    float peak = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        peak = fmaxf(peak, fabsf(bf16_weight(source[col])));
    }
    peak = warp_max(peak);
    if (lane == 0) {
        maxima[warp] = peak;
    }
    __syncthreads();
    if (warp == 0) {
        peak = warp_max(lane < 8 ? maxima[lane] : 0.0f);
        if (lane == 0) {
            maxima[0] = peak > 0.0f ? __fdividef(peak, 127.0f) : 1.0f;
            scales[row] = maxima[0];
        }
    }
    __syncthreads();
    const float scale = maxima[0];
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        dest[col] = static_cast<int8_t>(__float2int_rn(bf16_weight(source[col]) / scale));
    }
}

template <typename T, int Count> struct alignas(sizeof(T) * Count) Vector {
    T lane[Count];
};

// Cache-streaming loads evict one-use W8 data before the smaller persistent activations.
template <bool Stream, int Count>
__device__ __forceinline__ Vector<int8_t, Count> load_weight(const Vector<int8_t, Count>* address) {
    if constexpr (!Stream) {
        return *address;
    } else {
        static_assert(Count == 4 || Count == 8);
        using Word = std::conditional_t<Count == 4, unsigned, uint2>;
        const auto word = __ldcs(reinterpret_cast<const Word*>(address));
        Vector<int8_t, Count> value;
        memcpy(&value, &word, sizeof(value));
        return value;
    }
}

// Hopper TP1 reuses the same converted activations for adjacent output rows.
// Each row retains its eight FMA chains and the serial warp reduction tree.
template <int K, int Warps, int Batch>
__global__ __launch_bounds__(32 * Warps) void paired_gemv(const Vector<Bf16, 8>* input,
                                                          const Vector<int8_t, 8>* weight,
                                                          const float* scales, Bf16* output,
                                                          int rows) {
    constexpr int vectors = K / 8;
    constexpr int threads = kWarp * Warps;
    static_assert(vectors % threads == 0 && Batch <= 4);
    const int row = 2 * blockIdx.x;
    const int t = threadIdx.x;
    float sum[2][Batch][8] = {};
#pragma unroll 3
    for (int i = t; i < vectors; i += threads) {
        const auto a = weight[row * vectors + i];
        const auto b = weight[(row + 1) * vectors + i];
#pragma unroll
        for (int m = 0; m < Batch; ++m) {
            const auto x = input[m * vectors + i];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float value = __bfloat162float(x.lane[j]);
                sum[0][m][j] = fmaf(value, float(a.lane[j]), sum[0][m][j]);
                sum[1][m][j] = fmaf(value, float(b.lane[j]), sum[1][m][j]);
            }
        }
    }
    __shared__ float partial[Batch][Warps][2];
#pragma unroll
    for (int m = 0; m < Batch; ++m) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int span = 4; span; span /= 2) {
#pragma unroll
                for (int j = 0; j < span; ++j)
                    sum[r][m][j] += sum[r][m][j + span];
            }
            const float value = warp_sum<kWarp>(sum[r][m][0]);
            if (t % kWarp == 0)
                partial[m][t / kWarp][r] = value;
        }
    }
    __syncthreads();
    if (t < 2) {
#pragma unroll
        for (int m = 0; m < Batch; ++m) {
            float value = partial[m][0][t];
#pragma unroll
            for (int w = 1; w < Warps; ++w)
                value += partial[m][w][t];
            output[m * rows + row + t] = __float2bfloat16_rn(value * scales[row + t]);
        }
    }
}

// Verify a block with one load of each quantized weight vector for all rows.
// Preserve the single-token dispatch's FMA order and BF16 rounding.
template <int K, int Count, int Warps, int Rows, bool SwiGLU, int Batch, bool Stream, bool Packed>
__global__ __launch_bounds__(32 * Warps * Rows) void w8a16(const Vector<Bf16, Count>* input,
                                                           const Vector<int8_t, Count>* weight,
                                                           const float* scales, Bf16* output,
                                                           int rows) {
    constexpr int vectors = K / Count;
    constexpr int threads_per_row = kWarp * Warps;
    const int thread = threadIdx.x % threads_per_row;
    const int row = blockIdx.x * Rows + threadIdx.x / threads_per_row;
    const bool valid = row < rows;
    float sums[Batch][Count] = {};
    float ups[Batch][Count] = {};
    if (valid) {
        const auto* w = weight + static_cast<int64_t>(row) * vectors;
#pragma unroll 4
        for (int i = thread; i < vectors; i += threads_per_row) {
            Vector<int8_t, Count> q, u;
            if constexpr (Packed) {
                static_assert(SwiGLU && Count == 4 && Warps == 4);
                const auto pair =
                    __ldcs(reinterpret_cast<const uint2*>(weight) + row * vectors + i);
                memcpy(&q, &pair.x, sizeof(q));
                memcpy(&u, &pair.y, sizeof(u));
            } else {
                q = load_weight<Stream>(w + i);
                if constexpr (SwiGLU)
                    u = w[static_cast<int64_t>(rows) * vectors + i];
            }
#pragma unroll
            for (int b = 0; b < Batch; ++b) {
                const auto x = input[b * vectors + i];
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    float v = __bfloat162float(x.lane[j]);
                    sums[b][j] = fmaf(v, float(q.lane[j]), sums[b][j]);
                    if constexpr (SwiGLU)
                        ups[b][j] = fmaf(v, float(u.lane[j]), ups[b][j]);
                }
            }
        }
    }
    __shared__ float partial[Rows][Batch][Warps];
    __shared__ float up_partial[SwiGLU ? Rows : 1][SwiGLU ? Batch : 1][SwiGLU ? Warps : 1];
    int r = threadIdx.x / threads_per_row;
    int warp = thread / kWarp;
#pragma unroll
    for (int b = 0; b < Batch; ++b) {
        if constexpr (SwiGLU) {
            static_assert(Count == 4);
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                sums[b][0] += sums[b][j];
                ups[b][0] += ups[b][j];
            }
        } else {
#pragma unroll
            for (int span = Count / 2; span; span /= 2) {
#pragma unroll
                for (int j = 0; j < span; ++j)
                    sums[b][j] += sums[b][j + span];
            }
        }
        float gate = warp_sum<kWarp>(sums[b][0]);
        if (thread % kWarp == 0) {
            if constexpr (Warps == 1) {
                if (valid)
                    output[b * rows + row] = __float2bfloat16_rn(gate * scales[row]);
            } else
                partial[r][b][warp] = gate;
        }
        if constexpr (SwiGLU) {
            float up = warp_sum<kWarp>(ups[b][0]);
            if (thread % kWarp == 0)
                up_partial[r][b][warp] = up;
        }
    }
    if constexpr (Warps == 1)
        return;
    __syncthreads();
    if (valid && thread < Batch) {
        float sum = partial[r][thread][0];
        if constexpr (SwiGLU) {
            sum = (sum + partial[r][thread][2]) + (partial[r][thread][1] + partial[r][thread][3]);
        } else {
#pragma unroll
            for (int i = 1; i < Warps; ++i)
                sum += partial[r][thread][i];
        }
        const auto projected = __float2bfloat16_rn(sum * scales[row]);
        if constexpr (SwiGLU) {
            float up_sum = up_partial[r][thread][0];
            up_sum = (up_sum + up_partial[r][thread][2]) +
                     (up_partial[r][thread][1] + up_partial[r][thread][3]);
            float gate = __bfloat162float(projected);
            float inv;
            if constexpr (Packed) {
                // Preserve the reference packed FFN's division and BF16 boundaries.
                const float z = -gate * __int_as_float(0x3fb8aa3b);
                float power;
                asm("ex2.approx.f32 %0, %1;" : "=f"(power) : "f"(z));
                asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(1.f), "f"(1.f + power));
            } else {
                inv = sigmoid(gate);
            }
            const auto act = __float2bfloat16_rn(gate * inv);
            output[thread * rows + row] =
                __hmul(act, __float2bfloat16_rn(up_sum * scales[rows + row]));
        } else {
            output[thread * rows + row] = projected;
        }
    }
}

template <int K, int Width, int Warps, int Rows, bool SwiGLU = false, bool Stream = false,
          bool Packed = false>
void launch_gemv(const Tensor& input, const Tensor& weights, const Tensor& scales, Tensor& output,
                 W8Mode mode) {
    const int rows = output.size(1);
    TORCH_CHECK(input.size(1) == K, "DM1 W8A16 width mismatch");
    auto launch = [&](auto batch) {
        constexpr int m = decltype(batch)::value;
        const auto* x = reinterpret_cast<const Vector<Bf16, Width>*>(bf16(input));
        const auto* w =
            reinterpret_cast<const Vector<int8_t, Width>*>(weights.const_data_ptr<int8_t>());
        const auto* s = scales.const_data_ptr<float>();
        auto* y = mutable_bf16(output);
        const auto st = stream(input);
        if constexpr (m <= 4 && Width == 8 && (K == 2560 || K == 9216)) {
            if (mode == W8Mode::HopperSingle && rows % 2 == 0) {
                paired_gemv<K, Warps, m><<<rows / 2, Warps * kWarp, 0, st>>>(x, w, s, y, rows);
                return;
            }
        }
        if constexpr (K == 4096 && (m == 4 || m == 8)) {
            if (rows == 2560 &&
                (mode == W8Mode::BlackwellSingle || (mode == W8Mode::HopperSingle && m == 4))) {
                w8a16<K, Width, Warps, 1, false, m, true, false>
                    <<<rows, kWarp, 0, st>>>(x, w, s, y, rows);
                return;
            }
        }
        constexpr int per_block = Packed && m == 1 ? 2 : Rows;
        w8a16<K, Width, Warps, per_block, SwiGLU, m, Stream, Packed>
            <<<(rows + per_block - 1) / per_block, per_block * Warps * kWarp, 0, st>>>(x, w, s, y,
                                                                                       rows);
    };
    switch (input.size(0)) {
    case 1:
        launch(std::integral_constant<int, 1>{});
        break;
    case 2:
        launch(std::integral_constant<int, 2>{});
        break;
    case 3:
        launch(std::integral_constant<int, 3>{});
        break;
    case 6:
        launch(std::integral_constant<int, 6>{});
        break;
    case 4:
        launch(std::integral_constant<int, 4>{});
        break;
    case 8:
        launch(std::integral_constant<int, 8>{});
        break;
    default:
        TORCH_CHECK(false, "invalid W8A16 verification width");
    }
}

__global__ void causal_conv(const Bf16* projected, const float* weights, Bf16* tail, Bf16* conv,
                            int channels, int stride, int length) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    const int t = blockIdx.y;
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int source = t + tap - 3;
        float x = 0.0f;
        if (source >= 0) {
            x = __bfloat162float(projected[source * stride + channel]);
        }
        acc = fmaf(x, weights[tap * channels + channel], acc);
    }
    conv[t * channels + channel] = __float2bfloat16_rn(__fdividef(acc, 1.0f + __expf(-acc)));
    if (t == 0) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int source = length - 3 + i;
            tail[i * channels + channel] =
                source >= 0 ? projected[source * stride + channel] : __float2bfloat16_rn(0.0f);
        }
    }
}

} // namespace

Tensor decode_normalize(Tensor& input, const Tensor& weight, const Tensor& delta, bool parallel) {
    auto out = at::empty(input.sizes(), input.options().dtype(at::kBFloat16));
    auto* x = input.mutable_data_ptr<float>();
    auto* w = weight.const_data_ptr<float>();
    if (parallel && delta.defined()) {
        TORCH_CHECK(delta.dim() == 2 || delta.dim() == 3, "Invalid DM1 decode projection");
        TORCH_CHECK(delta.sizes().slice(delta.dim() - 2) == input.sizes(),
                    "Invalid DM1 decode shard shape");
        auto launch = [&](auto ranks) {
            tp_add_norm<decltype(ranks)::value><<<input.size(0), 640, 0, stream(input)>>>(
                reinterpret_cast<float2*>(x), reinterpret_cast<const float2*>(w), mutable_bf16(out),
                bf16(delta));
        };
        if (delta.dim() == 2)
            launch(std::integral_constant<int, 1>{});
        else if (delta.size(0) == 4)
            launch(std::integral_constant<int, 4>{});
        else {
            TORCH_CHECK(delta.size(0) == 8, "Unexpected decode shard count");
            launch(std::integral_constant<int, 8>{});
        }
    } else if (delta.defined()) {
        decode_norm<true><<<input.size(0), 640, 0, stream(input)>>>(
            reinterpret_cast<float4*>(x), reinterpret_cast<const float4*>(w), mutable_bf16(out),
            bf16(delta));
    } else {
        decode_norm<false><<<input.size(0), 640, 0, stream(input)>>>(
            reinterpret_cast<float4*>(x), reinterpret_cast<const float4*>(w), mutable_bf16(out),
            nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void quantize(const Tensor& weight, Tensor& values, Tensor& scales) {
    const auto cols = weight.size(1);
    if (weight.scalar_type() == at::kFloat) {
        quantize_rows<<<weight.size(0), 256, 0, stream(weight)>>>(
            weight.const_data_ptr<float>(), values.mutable_data_ptr<int8_t>(),
            scales.mutable_data_ptr<float>(), cols);
    } else {
        quantize_rows<<<weight.size(0), 256, 0, stream(weight)>>>(
            bf16(weight), values.mutable_data_ptr<int8_t>(), scales.mutable_data_ptr<float>(),
            cols);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Tensor pack_gate_up(const Tensor& quantized) {
    const auto rows = quantized.size(0);
    TORCH_CHECK(rows > 0 && rows % 2 == 0 && quantized.dim() == 2 && quantized.size(1) == 2560 &&
                    quantized.scalar_type() == at::kChar,
                "Invalid W8A16 gate/up shape");
    // Interleave gate and up in groups of four bytes. Row scales retain gate-then-up order.
    return quantized.view({2, rows / 2, 640, 4})
        .permute({1, 2, 0, 3})
        .contiguous()
        .view_as(quantized);
}

Tensor gemv(const Tensor& input, const Tensor& weight, const Tensor& scales, bool swiglu,
            W8Mode mode) {
    auto output = at::empty({input.size(0), weight.size(0) / (swiglu ? 2 : 1)}, input.options());
    if (swiglu && mode == W8Mode::HopperSingle) {
        launch_gemv<2560, 4, 4, 1, true, false, true>(input, weight, scales, output, mode);
    } else if (swiglu) {
        launch_gemv<2560, 4, 4, 1, true>(input, weight, scales, output, mode);
    } else {
        switch (input.size(1)) {
        case 2560:
            if (mode == W8Mode::HopperEight)
                launch_gemv<2560, 8, 2, 2, false, true>(input, weight, scales, output, mode);
            else
                launch_gemv<2560, 8, 2, 2>(input, weight, scales, output, mode);
            break;
        case 4096:
            launch_gemv<4096, 4, 1, 2>(input, weight, scales, output, mode);
            break;
        case 2048:
            launch_gemv<2048, 4, 1, 2>(input, weight, scales, output, mode);
            break;
        case 1024:
            launch_gemv<1024, 4, 1, 2>(input, weight, scales, output, mode);
            break;
        case 512:
            if (mode == W8Mode::HopperEight)
                launch_gemv<512, 4, 1, 2, false, true>(input, weight, scales, output, mode);
            else
                launch_gemv<512, 4, 1, 2>(input, weight, scales, output, mode);
            break;
        case 9216:
            launch_gemv<9216, 8, 4, 1>(input, weight, scales, output, mode);
            break;
        case 4608:
            launch_gemv<4608, 8, 2, 1>(input, weight, scales, output, mode);
            break;
        case 2304:
            launch_gemv<2304, 4, 2, 1>(input, weight, scales, output, mode);
            break;
        case 1152:
            if (mode == W8Mode::HopperEight)
                launch_gemv<1152, 4, 2, 1, false, true>(input, weight, scales, output, mode);
            else
                launch_gemv<1152, 4, 2, 1>(input, weight, scales, output, mode);
            break;
        default:
            TORCH_CHECK(false, "Unsupported DM1 VLM GEMV width ", input.size(1));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

Tensor convolve(const Tensor& projected, const Tensor& weight, Tensor& tail) {
    const int channels = weight.size(1);
    const int length = projected.size(0);
    auto conv = at::empty({length, channels}, projected.options());
    const dim3 grid((channels + 127) / 128, length);
    causal_conv<<<grid, 128, 0, stream(projected)>>>(
        bf16(projected), weight.const_data_ptr<float>(), mutable_bf16(tail), mutable_bf16(conv),
        channels, projected.size(1), length);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return conv;
}

} // namespace dm1::vlm_cuda

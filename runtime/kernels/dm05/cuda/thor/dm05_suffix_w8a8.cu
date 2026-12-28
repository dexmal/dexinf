#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kMmaRows = 16;

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(src));
}

__device__ __forceinline__ void mma_int8(int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int8_t quantize_int8(float value, float scale) {
    return static_cast<int8_t>(max(-127, min(127, __float2int_rn(value / scale))));
}

__device__ __forceinline__ float gelu_tanh(float x) {
    constexpr float kAlpha = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(kAlpha * (x + 0.044715f * x * x * x)));
}

template <int TileN, int TileK, int GroupK>
__global__ __launch_bounds__((TileN / 16) * 32) void linear_rows_int8_kernel(
    const int8_t* __restrict__ x, const float* __restrict__ x_scales,
    const int8_t* __restrict__ weight, const float* __restrict__ weight_scales,
    __nv_bfloat16* __restrict__ out, int n, int k, int x_scale_stride, int rows) {
    const int row_start = static_cast<int>(blockIdx.y) * kMmaRows;
    const int kRows = min(kMmaRows, rows - row_start);
    x += row_start * k;
    x_scales += row_start * x_scale_stride;
    out += row_start * n;
    constexpr int kWarps = TileN / 16;
    constexpr int kThreads = kWarps * 32;
    constexpr int kAstride = TileK + 16;
    // Pad shared weight rows to spread MMA fragment loads across banks.
    // Global layout and the number of 16-byte async copies remain unchanged.
    constexpr int kWstride = TileK + 16;
    constexpr int kAVectors = kMmaRows * TileK / 16;
    constexpr int kWVectors = TileN * TileK / 16;
    static_assert(TileN == 16 || TileN == 32 || TileN == 64 || TileN == 128);
    static_assert(TileK == 32 || TileK == 64 || TileK == 128 || TileK == 256);
    static_assert((TileK % GroupK == 0) || (GroupK % TileK == 0));
    constexpr int kGroupsPerTile = TileK > GroupK ? TileK / GroupK : 1;
    constexpr int kMmasPerGroup = TileK / kGroupsPerTile / 32;

    const int bn = static_cast<int>(blockIdx.x) * TileN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int fragment_row = lane >> 2;
    const int kk = (lane & 3) * 4;

    __shared__ __align__(16) int8_t sa[2][kMmaRows * kAstride];
    __shared__ __align__(16) int8_t sw[2][TileN * kWstride];

    float accum[2][4] = {};
    float weight_scale[2][2];
#pragma unroll
    for (int jb = 0; jb < 2; ++jb) {
        const int output_col = warp * 16 + jb * 8 + (lane & 3) * 2;
        const int global_n0 = min(bn + output_col, n - 1);
        const int global_n1 = min(bn + output_col + 1, n - 1);
        weight_scale[jb][0] = weight_scales[global_n0];
        weight_scale[jb][1] = weight_scales[global_n1];
    }

    auto load = [&](int buffer, int tile) {
        const int k0 = tile * TileK;
        for (int index = tid; index < kAVectors; index += kThreads) {
            const int row = index / (TileK / 16);
            const int offset = (index % (TileK / 16)) * 16;
            const int global_row = min(row, kRows - 1);
            cp16(&sa[buffer][row * kAstride + offset],
                 &x[static_cast<size_t>(global_row) * k + k0 + offset]);
        }
        for (int index = tid; index < kWVectors; index += kThreads) {
            const int row = index / (TileK / 16);
            const int offset = (index % (TileK / 16)) * 16;
            const int global_row = min(bn + row, n - 1);
            cp16(&sw[buffer][row * kWstride + offset],
                 &weight[static_cast<size_t>(global_row) * k + k0 + offset]);
        }
    };

    const int tiles = k / TileK;
    load(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (tiles > 1) {
        load(1, 1);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (int tile = 0; tile < tiles; ++tile) {
        const int buffer = tile & 1;
        if (tile + 1 < tiles) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

#pragma unroll
        for (int tile_group = 0; tile_group < kGroupsPerTile; ++tile_group) {
            int32_t tile_accum[2][4] = {};
#pragma unroll
            for (int sub = 0; sub < kMmasPerGroup; ++sub) {
                const int kb = (tile_group * kMmasPerGroup + sub) * 32;
                const int8_t* a0p = &sa[buffer][fragment_row * kAstride + kb + kk];
                const int8_t* a1p = &sa[buffer][(fragment_row + 8) * kAstride + kb + kk];
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 16);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 16);

#pragma unroll
                for (int jb = 0; jb < 2; ++jb) {
                    const int local_n = warp * 16 + jb * 8 + fragment_row;
                    const int8_t* row = &sw[buffer][local_n * kWstride + kb + kk];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + 16);
                    mma_int8(tile_accum[jb][0], tile_accum[jb][1], tile_accum[jb][2],
                             tile_accum[jb][3], a0, a1, a2, a3, b0, b1);
                }
            }

            const int scale_group = (tile * TileK + tile_group * (TileK / kGroupsPerTile)) / GroupK;
            const int top_row = min(fragment_row, kRows - 1);
            const int bottom_row = min(fragment_row + 8, kRows - 1);
            const float top_scale = x_scales[top_row * x_scale_stride + scale_group];
            const float bottom_scale = x_scales[bottom_row * x_scale_stride + scale_group];
#pragma unroll
            for (int jb = 0; jb < 2; ++jb) {
                accum[jb][0] += float(tile_accum[jb][0]) * top_scale;
                accum[jb][1] += float(tile_accum[jb][1]) * top_scale;
                accum[jb][2] += float(tile_accum[jb][2]) * bottom_scale;
                accum[jb][3] += float(tile_accum[jb][3]) * bottom_scale;
            }
        }

        __syncthreads();
        if (tile + 2 < tiles) {
            load(buffer, tile + 2);
            asm volatile("cp.async.commit_group;\n" ::);
        }
    }

    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
#pragma unroll
    for (int jb = 0; jb < 2; ++jb) {
        const int col = bn + warp * 16 + jb * 8 + cc;
        if (cr < kRows && col < n) {
            out[static_cast<size_t>(cr) * n + col] =
                __float2bfloat16(accum[jb][0] * weight_scale[jb][0]);
        }
        if (cr + 8 < kRows && col < n) {
            out[static_cast<size_t>(cr + 8) * n + col] =
                __float2bfloat16(accum[jb][2] * weight_scale[jb][0]);
        }
        if (cr < kRows && col + 1 < n) {
            out[static_cast<size_t>(cr) * n + col + 1] =
                __float2bfloat16(accum[jb][1] * weight_scale[jb][1]);
        }
        if (cr + 8 < kRows && col + 1 < n) {
            out[static_cast<size_t>(cr + 8) * n + col + 1] =
                __float2bfloat16(accum[jb][3] * weight_scale[jb][1]);
        }
    }
}

template <int TileN, int TileK>
__global__ __launch_bounds__((TileN / 8) * 32) void geglu_gate_up_rows_int8_kernel(
    const int8_t* __restrict__ x, const float* __restrict__ x_scales,
    const int8_t* __restrict__ weight, const float* __restrict__ weight_scales,
    int8_t* __restrict__ hidden, float* __restrict__ hidden_scales, int width, int k,
    int x_scale_stride, int hidden_scale_stride, int rows) {
    const int row_start = static_cast<int>(blockIdx.y) * kMmaRows;
    const int kRows = min(kMmaRows, rows - row_start);
    x += row_start * k;
    x_scales += row_start * x_scale_stride;
    hidden += row_start * width;
    hidden_scales += row_start * hidden_scale_stride;
    constexpr int kWarps = TileN / 8;
    constexpr int kThreads = kWarps * 32;
    constexpr int kAstride = TileK + 16;
    // Pad shared weight rows to spread MMA fragment loads across banks.
    // Global layout and the number of 16-byte async copies remain unchanged.
    constexpr int kWstride = TileK + 16;
    constexpr int kAVectors = kMmaRows * TileK / 16;
    constexpr int kWRows = 2 * TileN;
    constexpr int kWVectors = kWRows * TileK / 16;
    static_assert(TileN == 64, "W8A8 GeGLU quantization uses one 64-wide scale group");
    static_assert(TileK == 32 || TileK == 64 || TileK == 128 || TileK == 256);

    const int bn = static_cast<int>(blockIdx.x) * TileN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int fragment_row = lane >> 2;
    const int kk = (lane & 3) * 4;
    const int local_n = warp * 8 + fragment_row;

    __shared__ __align__(16) int8_t sa[2][kMmaRows * kAstride];
    __shared__ __align__(16) int8_t sw[2][kWRows * kWstride];
    __shared__ float activated[kMmaRows][TileN];

    int32_t gate[4] = {};
    int32_t up[4] = {};

    auto load = [&](int buffer, int tile) {
        const int k0 = tile * TileK;
        for (int index = tid; index < kAVectors; index += kThreads) {
            const int row = index / (TileK / 16);
            const int offset = (index % (TileK / 16)) * 16;
            const int global_row = min(row, kRows - 1);
            cp16(&sa[buffer][row * kAstride + offset],
                 &x[static_cast<size_t>(global_row) * k + k0 + offset]);
        }
        for (int index = tid; index < kWVectors; index += kThreads) {
            const int row = index / (TileK / 16);
            const int offset = (index % (TileK / 16)) * 16;
            const bool is_up = row >= TileN;
            const int tile_row = is_up ? row - TileN : row;
            const int output_row = min(bn + tile_row, width - 1);
            const int global_row = output_row + (is_up ? width : 0);
            cp16(&sw[buffer][row * kWstride + offset],
                 &weight[static_cast<size_t>(global_row) * k + k0 + offset]);
        }
    };

    const int tiles = k / TileK;
    load(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (tiles > 1) {
        load(1, 1);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (int tile = 0; tile < tiles; ++tile) {
        const int buffer = tile & 1;
        if (tile + 1 < tiles) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < TileK / 32; ++sub) {
            const int kb = sub * 32;
            const int8_t* a0p = &sa[buffer][fragment_row * kAstride + kb + kk];
            const int8_t* a1p = &sa[buffer][(fragment_row + 8) * kAstride + kb + kk];
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 16);

            const int8_t* gate_row = &sw[buffer][local_n * kWstride + kb + kk];
            const int8_t* up_row = &sw[buffer][(TileN + local_n) * kWstride + kb + kk];
            const uint32_t gate_b0 = *reinterpret_cast<const uint32_t*>(gate_row);
            const uint32_t gate_b1 = *reinterpret_cast<const uint32_t*>(gate_row + 16);
            const uint32_t up_b0 = *reinterpret_cast<const uint32_t*>(up_row);
            const uint32_t up_b1 = *reinterpret_cast<const uint32_t*>(up_row + 16);
            mma_int8(gate[0], gate[1], gate[2], gate[3], a0, a1, a2, a3, gate_b0, gate_b1);
            mma_int8(up[0], up[1], up[2], up[3], a0, a1, a2, a3, up_b0, up_b1);
        }

        __syncthreads();
        if (tile + 2 < tiles) {
            load(buffer, tile + 2);
            asm volatile("cp.async.commit_group;\n" ::);
        }
    }

    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int local_col = warp * 8 + cc;
    const int global_col0 = min(bn + local_col, width - 1);
    const int global_col1 = min(global_col0 + 1, width - 1);
    const float gate_scale0 = weight_scales[global_col0];
    const float gate_scale1 = weight_scales[global_col1];
    const float up_scale0 = weight_scales[width + global_col0];
    const float up_scale1 = weight_scales[width + global_col1];
    const float x_scale0 = x_scales[min(cr, kRows - 1) * x_scale_stride];
    const float x_scale8 = x_scales[min(cr + 8, kRows - 1) * x_scale_stride];

    if (cr < kRows && bn + local_col < width) {
        const float gate_value = float(gate[0]) * x_scale0 * gate_scale0;
        const float up_value = float(up[0]) * x_scale0 * up_scale0;
        activated[cr][local_col] = gelu_tanh(gate_value) * up_value;
    }
    if (cr + 8 < kRows && bn + local_col < width) {
        const float gate_value = float(gate[2]) * x_scale8 * gate_scale0;
        const float up_value = float(up[2]) * x_scale8 * up_scale0;
        activated[cr + 8][local_col] = gelu_tanh(gate_value) * up_value;
    }
    if (cr < kRows && bn + local_col + 1 < width) {
        const float gate_value = float(gate[1]) * x_scale0 * gate_scale1;
        const float up_value = float(up[1]) * x_scale0 * up_scale1;
        activated[cr][local_col + 1] = gelu_tanh(gate_value) * up_value;
    }
    if (cr + 8 < kRows && bn + local_col + 1 < width) {
        const float gate_value = float(gate[3]) * x_scale8 * gate_scale1;
        const float up_value = float(up[3]) * x_scale8 * up_scale1;
        activated[cr + 8][local_col + 1] = gelu_tanh(gate_value) * up_value;
    }
    __syncthreads();

    for (int row = warp; row < kRows; row += kWarps) {
        const float value0 = activated[row][lane];
        const float value1 = activated[row][lane + 32];
        float absmax = max(fabsf(value0), fabsf(value1));
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            absmax = max(absmax, __shfl_down_sync(0xffffffff, absmax, delta));
        }
        absmax = __shfl_sync(0xffffffff, absmax, 0);
        const float activation_scale = max(absmax / 127.0f, 1.0e-8f);
        if (lane == 0) {
            hidden_scales[row * hidden_scale_stride + bn / TileN] = activation_scale;
        }
        hidden[static_cast<size_t>(row) * width + bn + lane] =
            quantize_int8(value0, activation_scale);
        hidden[static_cast<size_t>(row) * width + bn + lane + 32] =
            quantize_int8(value1, activation_scale);
    }
}

template <int TileN, int TileK, int GroupK>
int launch_linear_int8(const void* x, const void* x_scales, const void* weight,
                       const void* weight_scales, void* out, int n, int k, int x_scale_stride,
                       int rows, cudaStream_t stream) {
    constexpr int kThreads = (TileN / 16) * 32;
    linear_rows_int8_kernel<TileN, TileK, GroupK>
        <<<dim3((n + TileN - 1) / TileN, (rows + 15) / 16), kThreads, 0, stream>>>(
            static_cast<const int8_t*>(x), static_cast<const float*>(x_scales),
            static_cast<const int8_t*>(weight), static_cast<const float*>(weight_scales),
            static_cast<__nv_bfloat16*>(out), n, k, x_scale_stride, rows);
    return static_cast<int>(cudaGetLastError());
}

template <int TileN, int TileK>
int dispatch_linear_int8_group(const void* x, const void* x_scales, const void* weight,
                               const void* weight_scales, void* out, int n, int k,
                               int x_scale_stride, int x_scale_group_k, int rows,
                               cudaStream_t stream) {
    if (x_scale_group_k == 64) {
        return launch_linear_int8<TileN, TileK, 64>(x, x_scales, weight, weight_scales, out, n, k,
                                                    x_scale_stride, rows, stream);
    }
    if (x_scale_group_k == 1024) {
        return launch_linear_int8<TileN, TileK, 1024>(x, x_scales, weight, weight_scales, out, n, k,
                                                      x_scale_stride, rows, stream);
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

template <int TileN, int TileK>
int launch_geglu_int8(const void* x, const void* x_scales, const void* weight,
                      const void* weight_scales, void* hidden, void* hidden_scales, int width,
                      int k, int x_scale_stride, int hidden_scale_stride, int rows,
                      cudaStream_t stream) {
    constexpr int kThreads = (TileN / 8) * 32;
    geglu_gate_up_rows_int8_kernel<TileN, TileK>
        <<<dim3((width + TileN - 1) / TileN, (rows + 15) / 16), kThreads, 0, stream>>>(
            static_cast<const int8_t*>(x), static_cast<const float*>(x_scales),
            static_cast<const int8_t*>(weight), static_cast<const float*>(weight_scales),
            static_cast<int8_t*>(hidden), static_cast<float*>(hidden_scales), width, k,
            x_scale_stride, hidden_scale_stride, rows);
    return static_cast<int>(cudaGetLastError());
}

} // namespace

int dm05_w8a8_linear_rows_int8(const void* x, const void* x_scales, const void* weight,
                               const void* weight_scales, void* out, int n, int k,
                               int x_scale_stride, int x_scale_group_k, int variant, int rows,
                               cudaStream_t stream) {
    if (rows <= 0 || !x || !x_scales || !weight || !weight_scales || !out || n <= 0 || k <= 0 ||
        k % 256 != 0 || x_scale_stride <= 0 || x_scale_group_k <= 0 || k % x_scale_group_k != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    switch (variant) {
    case 8:
        return dispatch_linear_int8_group<32, 256>(x, x_scales, weight, weight_scales, out, n, k,
                                                   x_scale_stride, x_scale_group_k, rows, stream);
    case 9:
        return dispatch_linear_int8_group<64, 256>(x, x_scales, weight, weight_scales, out, n, k,
                                                   x_scale_stride, x_scale_group_k, rows, stream);
    default:
        return static_cast<int>(cudaErrorInvalidValue);
    }
}

int dm05_w8a8_geglu_gate_up_rows_int8(const void* x, const void* x_scales, const void* weight,
                                      const void* weight_scales, void* hidden, void* hidden_scales,
                                      int width, int k, int x_scale_stride, int hidden_scale_stride,
                                      int variant, int rows, cudaStream_t stream) {
    if (rows <= 0 || !x || !x_scales || !weight || !weight_scales || !hidden || !hidden_scales ||
        width <= 0 || width % 64 != 0 || k <= 0 || k % 256 != 0 || x_scale_stride <= 0 ||
        hidden_scale_stride <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    switch (variant) {
    case 1:
        return launch_geglu_int8<64, 256>(x, x_scales, weight, weight_scales, hidden, hidden_scales,
                                          width, k, x_scale_stride, hidden_scale_stride, rows,
                                          stream);
    default:
        return static_cast<int>(cudaErrorInvalidValue);
    }
}

int dm05_w8a8_geglu_ffn_rows_int8(const void* x, const void* x_scales, const void* gate_up_weight,
                                  const void* gate_up_scales, const void* down_weight,
                                  const void* down_scales, void* hidden, void* hidden_scales,
                                  void* out, int width, int out_width, int k, int x_scale_stride,
                                  int hidden_scale_stride, int gate_variant, int down_variant,
                                  int rows, cudaStream_t stream) {
    int rc = dm05_w8a8_geglu_gate_up_rows_int8(x, x_scales, gate_up_weight, gate_up_scales, hidden,
                                               hidden_scales, width, k, x_scale_stride,
                                               hidden_scale_stride, gate_variant, rows, stream);
    if (rc != static_cast<int>(cudaSuccess)) {
        return rc;
    }
    return dm05_w8a8_linear_rows_int8(hidden, hidden_scales, down_weight, down_scales, out,
                                      out_width, width, hidden_scale_stride, 64, down_variant, rows,
                                      stream);
}

// Isolated correctness experiment. Not linked into the product runtime.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int H = 2560;
__device__ __forceinline__ float Sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value = __fadd_rn(value, __shfl_down_sync(0xffffffffU, value, offset));
  return value;
}
__device__ __forceinline__ float Finish(float* accum) {
  float sum = __fadd_rn(accum[0], accum[1]);
  sum = __fadd_rn(sum, accum[2]);
  sum = __fadd_rn(sum, accum[3]);
  sum = Sum(sum);
  float rms = 0.0f;
  if (threadIdx.x == 0) rms = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / H), 1.0e-6f));
  return __shfl_sync(0xffffffffU, rms, 0);
}
template<bool RoundPost, bool RoundResidualSum>
__global__ void Kernel(const __nv_bfloat16* attn, const __nv_bfloat16* hidden,
                       const __nv_bfloat16* post_weight, const __nv_bfloat16* pre_weight,
                       __nv_bfloat16* residual, __nv_bfloat16* mlp, int rows) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int lane = threadIdx.x;
  if (row >= rows) return;
  const long long start = static_cast<long long>(row) * H;
  float squares[4] = {0, 0, 0, 0};
  for (int vector = lane; vector < H / 4; vector += 32) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x = __bfloat162float(attn[start + vector * 4 + j]);
      squares[j] = __fadd_rn(squares[j], __fmul_rn(x, x));
    }
  }
  const float post_rms = Finish(squares);
  float residual_squares[4] = {0, 0, 0, 0};
  for (int vector = lane; vector < H / 4; vector += 32) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int h = vector * 4 + j;
      float normalized = __fmul_rn(__fmul_rn(__bfloat162float(attn[start + h]), post_rms),
                                   __fadd_rn(1.0f, __bfloat162float(post_weight[h])));
      if constexpr (RoundPost) normalized = __bfloat162float(__float2bfloat16_rn(normalized));
      float value = __fadd_rn(__bfloat162float(hidden[start + h]), normalized);
      const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
      residual[start + h] = rounded;
      if constexpr (RoundResidualSum) value = __bfloat162float(rounded);
      residual_squares[j] = __fadd_rn(residual_squares[j], __fmul_rn(value, value));
    }
  }
  const float pre_rms = Finish(residual_squares);
  __syncwarp();  // The final strided read differs from the vectorized producer lanes.
  for (int h = lane; h < H; h += 32) {
    const float value = __bfloat162float(residual[start + h]);
    mlp[start + h] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, pre_rms),
                                               __fadd_rn(1.0f, __bfloat162float(pre_weight[h]))));
  }
}
}
extern "C" int postnorm_launch(const void* attn, const void* hidden,
                               const void* post, const void* pre,
                               void* residual, void* mlp, int rows, int mode, void* stream) {
  if (!attn || !hidden || !post || !pre || !residual || !mlp || rows <= 0 || rows > 1024 || mode < 0 || mode > 3)
    return static_cast<int>(cudaErrorInvalidValue);
  const auto a = static_cast<const __nv_bfloat16*>(attn);
  const auto h = static_cast<const __nv_bfloat16*>(hidden);
  const auto p = static_cast<const __nv_bfloat16*>(post);
  const auto q = static_cast<const __nv_bfloat16*>(pre);
  auto r = static_cast<__nv_bfloat16*>(residual);
  auto m = static_cast<__nv_bfloat16*>(mlp);
  const dim3 block(32, 4);
  const dim3 grid((rows + 3) / 4);
  auto s = static_cast<cudaStream_t>(stream);
  if (mode == 0) Kernel<false, false><<<grid, block, 0, s>>>(a,h,p,q,r,m,rows);
  if (mode == 1) Kernel<true, false><<<grid, block, 0, s>>>(a,h,p,q,r,m,rows);
  if (mode == 2) Kernel<false, true><<<grid, block, 0, s>>>(a,h,p,q,r,m,rows);
  if (mode == 3) Kernel<true, true><<<grid, block, 0, s>>>(a,h,p,q,r,m,rows);
  return static_cast<int>(cudaGetLastError());
}

#include <cuda_bf16.h>

#ifndef DM05_PREFIX_RMSNORM_ROWS
#error "DM05_PREFIX_RMSNORM_ROWS must be defined by the artifact generator"
#endif

namespace {

constexpr int kRows = DM05_PREFIX_RMSNORM_ROWS;
constexpr int kHidden = 2560;

__device__ __forceinline__ float WarpSum(float value) {
  // Match the descending butterfly used by PyTorch's CUDA reduction.  The
  // explicit round-to-nearest operations are part of the numerical contract.
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = __fadd_rn(
        value, __shfl_down_sync(0xffffffffU, value, offset));
  }
  return value;
}

}  // namespace

extern "C" __global__ void dm05_prefix_input_rmsnorm_sm89(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    __nv_bfloat16* output) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= kRows) {
    return;
  }

  float accumulators[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  const __nv_bfloat16* row_input =
      input + static_cast<long long>(row) * kHidden;
  for (int vector_index = lane; vector_index < kHidden / 4;
       vector_index += 32) {
    const int base = vector_index * 4;
    const float value0 = __bfloat162float(row_input[base]);
    const float value1 = __bfloat162float(row_input[base + 1]);
    const float value2 = __bfloat162float(row_input[base + 2]);
    const float value3 = __bfloat162float(row_input[base + 3]);
    accumulators[0] =
        __fadd_rn(accumulators[0], __fmul_rn(value0, value0));
    accumulators[1] =
        __fadd_rn(accumulators[1], __fmul_rn(value1, value1));
    accumulators[2] =
        __fadd_rn(accumulators[2], __fmul_rn(value2, value2));
    accumulators[3] =
        __fadd_rn(accumulators[3], __fmul_rn(value3, value3));
  }

  float square_sum = __fadd_rn(accumulators[0], accumulators[1]);
  square_sum = __fadd_rn(square_sum, accumulators[2]);
  square_sum = __fadd_rn(square_sum, accumulators[3]);
  square_sum = WarpSum(square_sum);

  float inverse_rms = 0.0F;
  if (lane == 0) {
    const float mean = __fmul_rn(square_sum, 1.0F / 2560.0F);
    inverse_rms = rsqrtf(__fadd_rn(mean, 1.0e-6F));
  }
  inverse_rms = __shfl_sync(0xffffffffU, inverse_rms, 0);

  for (int hidden = lane; hidden < kHidden; hidden += 32) {
    const float value = __bfloat162float(row_input[hidden]);
    const float norm_weight =
        __fadd_rn(1.0F, __bfloat162float(weight[hidden]));
    const float normalized = __fmul_rn(value, inverse_rms);
    output[static_cast<long long>(row) * kHidden + hidden] =
        __float2bfloat16_rn(__fmul_rn(normalized, norm_weight));
  }
}

#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4
CUresult dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr);

CUresult dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr){
  if ((probs_ptr % 16 == 0) && (prefix_value_ptr % 16 == 0) && (suffix_value_ptr % 16 == 0) && (out_ptr % 16 == 0))
    return dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314(stream, probs_ptr, prefix_value_ptr, suffix_value_ptr, out_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4
void load_dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314();
void load_dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4() {
  load_dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314();
}

// unload for: dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4
void unload_dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314();
void unload_dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4() {
  unload_dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr);
kernel_func_t dm05_robotwin_suffix_attn_value_b1024_kernels[] = {
  dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4,
};

int dm05_robotwin_suffix_attn_value_b1024_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_attn_value_b1024_kernels) / sizeof(dm05_robotwin_suffix_attn_value_b1024_kernels[0]));
}

CUresult dm05_robotwin_suffix_attn_value_b1024(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_attn_value_b1024_kernels));
  return dm05_robotwin_suffix_attn_value_b1024_kernels[algo_id](stream, probs_ptr, prefix_value_ptr, suffix_value_ptr, out_ptr);
}

void load_dm05_robotwin_suffix_attn_value_b1024(void){
  load_dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4();
}

void unload_dm05_robotwin_suffix_attn_value_b1024(void){
  unload_dm05_robotwin_suffix_attn_value_b1024_1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4();
}


CUresult dm05_robotwin_suffix_attn_value_b1024_default(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr){
  return dm05_robotwin_suffix_attn_value_b1024(stream, probs_ptr, prefix_value_ptr, suffix_value_ptr, out_ptr, 0);
}

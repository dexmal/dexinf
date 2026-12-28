#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3
CUresult dm05_robotwin_suffix_qkv_qknorm_rope_6f1f0774_0d1d2d3d4d5d6d7d8910111213141516(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr);

CUresult dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr){
  if ((qkv_ptr % 16 == 0) && (q_norm_weight_ptr % 16 == 0) && (k_norm_weight_ptr % 16 == 0) && (cos_ptr % 16 == 0) && (sin_ptr % 16 == 0) && (query_ptr % 16 == 0) && (key_ptr % 16 == 0) && (value_ptr % 16 == 0))
    return dm05_robotwin_suffix_qkv_qknorm_rope_6f1f0774_0d1d2d3d4d5d6d7d8910111213141516(stream, qkv_ptr, q_norm_weight_ptr, k_norm_weight_ptr, cos_ptr, sin_ptr, query_ptr, key_ptr, value_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3
void load_dm05_robotwin_suffix_qkv_qknorm_rope_6f1f0774_0d1d2d3d4d5d6d7d8910111213141516();
void load_dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3() {
  load_dm05_robotwin_suffix_qkv_qknorm_rope_6f1f0774_0d1d2d3d4d5d6d7d8910111213141516();
}

// unload for: dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3
void unload_dm05_robotwin_suffix_qkv_qknorm_rope_6f1f0774_0d1d2d3d4d5d6d7d8910111213141516();
void unload_dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3() {
  unload_dm05_robotwin_suffix_qkv_qknorm_rope_6f1f0774_0d1d2d3d4d5d6d7d8910111213141516();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr);
kernel_func_t dm05_robotwin_suffix_qkv_qknorm_rope_kernels[] = {
  dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3,
};

int dm05_robotwin_suffix_qkv_qknorm_rope_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_qkv_qknorm_rope_kernels) / sizeof(dm05_robotwin_suffix_qkv_qknorm_rope_kernels[0]));
}

CUresult dm05_robotwin_suffix_qkv_qknorm_rope(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_qkv_qknorm_rope_kernels));
  return dm05_robotwin_suffix_qkv_qknorm_rope_kernels[algo_id](stream, qkv_ptr, q_norm_weight_ptr, k_norm_weight_ptr, cos_ptr, sin_ptr, query_ptr, key_ptr, value_ptr);
}

void load_dm05_robotwin_suffix_qkv_qknorm_rope(void){
  load_dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3();
}

void unload_dm05_robotwin_suffix_qkv_qknorm_rope(void){
  unload_dm05_robotwin_suffix_qkv_qknorm_rope_50x1x50x256x8x4x4096x1em06x256_warps8xstages3();
}


CUresult dm05_robotwin_suffix_qkv_qknorm_rope_default(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr){
  return dm05_robotwin_suffix_qkv_qknorm_rope(stream, qkv_ptr, q_norm_weight_ptr, k_norm_weight_ptr, cos_ptr, sin_ptr, query_ptr, key_ptr, value_ptr, 0);
}

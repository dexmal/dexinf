#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4
CUresult dm05_robotwin_suffix_qk_logits_b1024_787cd4a2_0d1d2d3d4d5678910111213141516(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr prefix_key_ptr, CUdeviceptr suffix_key_ptr, CUdeviceptr prefix_visible_mask_ptr, CUdeviceptr logits_ptr);

CUresult dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr prefix_key_ptr, CUdeviceptr suffix_key_ptr, CUdeviceptr prefix_visible_mask_ptr, CUdeviceptr logits_ptr){
  if ((query_ptr % 16 == 0) && (prefix_key_ptr % 16 == 0) && (suffix_key_ptr % 16 == 0) && (prefix_visible_mask_ptr % 16 == 0) && (logits_ptr % 16 == 0))
    return dm05_robotwin_suffix_qk_logits_b1024_787cd4a2_0d1d2d3d4d5678910111213141516(stream, query_ptr, prefix_key_ptr, suffix_key_ptr, prefix_visible_mask_ptr, logits_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4
void load_dm05_robotwin_suffix_qk_logits_b1024_787cd4a2_0d1d2d3d4d5678910111213141516();
void load_dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4() {
  load_dm05_robotwin_suffix_qk_logits_b1024_787cd4a2_0d1d2d3d4d5678910111213141516();
}

// unload for: dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4
void unload_dm05_robotwin_suffix_qk_logits_b1024_787cd4a2_0d1d2d3d4d5678910111213141516();
void unload_dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4() {
  unload_dm05_robotwin_suffix_qk_logits_b1024_787cd4a2_0d1d2d3d4d5678910111213141516();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr prefix_key_ptr, CUdeviceptr suffix_key_ptr, CUdeviceptr prefix_visible_mask_ptr, CUdeviceptr logits_ptr);
kernel_func_t dm05_robotwin_suffix_qk_logits_b1024_kernels[] = {
  dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4,
};

int dm05_robotwin_suffix_qk_logits_b1024_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_qk_logits_b1024_kernels) / sizeof(dm05_robotwin_suffix_qk_logits_b1024_kernels[0]));
}

CUresult dm05_robotwin_suffix_qk_logits_b1024(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr prefix_key_ptr, CUdeviceptr suffix_key_ptr, CUdeviceptr prefix_visible_mask_ptr, CUdeviceptr logits_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_qk_logits_b1024_kernels));
  return dm05_robotwin_suffix_qk_logits_b1024_kernels[algo_id](stream, query_ptr, prefix_key_ptr, suffix_key_ptr, prefix_visible_mask_ptr, logits_ptr);
}

void load_dm05_robotwin_suffix_qk_logits_b1024(void){
  load_dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4();
}

void unload_dm05_robotwin_suffix_qk_logits_b1024(void){
  unload_dm05_robotwin_suffix_qk_logits_b1024_1x1024x50x1074x1074x8x4x256x0p0625x16x32x64_warps4xstages4();
}


CUresult dm05_robotwin_suffix_qk_logits_b1024_default(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr prefix_key_ptr, CUdeviceptr suffix_key_ptr, CUdeviceptr prefix_visible_mask_ptr, CUdeviceptr logits_ptr){
  return dm05_robotwin_suffix_qk_logits_b1024(stream, query_ptr, prefix_key_ptr, suffix_key_ptr, prefix_visible_mask_ptr, logits_ptr, 0);
}

#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3
CUresult dm05_robotwin_suffix_attn_postnorm_residual_prenorm_069a2a6c_0d1d2d3d4d5d6d78910111213141516(CUstream stream, CUdeviceptr attn_ptr, CUdeviceptr suffix_ptr, CUdeviceptr attn_gate_ptr, CUdeviceptr post_norm_weight_ptr, CUdeviceptr mlp_modulation_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr);

CUresult dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3(CUstream stream, CUdeviceptr attn_ptr, CUdeviceptr suffix_ptr, CUdeviceptr attn_gate_ptr, CUdeviceptr post_norm_weight_ptr, CUdeviceptr mlp_modulation_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr){
  if ((attn_ptr % 16 == 0) && (suffix_ptr % 16 == 0) && (attn_gate_ptr % 16 == 0) && (post_norm_weight_ptr % 16 == 0) && (mlp_modulation_ptr % 16 == 0) && (residual_ptr % 16 == 0) && (mlp_input_ptr % 16 == 0))
    return dm05_robotwin_suffix_attn_postnorm_residual_prenorm_069a2a6c_0d1d2d3d4d5d6d78910111213141516(stream, attn_ptr, suffix_ptr, attn_gate_ptr, post_norm_weight_ptr, mlp_modulation_ptr, residual_ptr, mlp_input_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3
void load_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_069a2a6c_0d1d2d3d4d5d6d78910111213141516();
void load_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3() {
  load_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_069a2a6c_0d1d2d3d4d5d6d78910111213141516();
}

// unload for: dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3
void unload_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_069a2a6c_0d1d2d3d4d5d6d78910111213141516();
void unload_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3() {
  unload_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_069a2a6c_0d1d2d3d4d5d6d78910111213141516();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr attn_ptr, CUdeviceptr suffix_ptr, CUdeviceptr attn_gate_ptr, CUdeviceptr post_norm_weight_ptr, CUdeviceptr mlp_modulation_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr);
kernel_func_t dm05_robotwin_suffix_attn_postnorm_residual_prenorm_kernels[] = {
  dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3,
};

int dm05_robotwin_suffix_attn_postnorm_residual_prenorm_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_attn_postnorm_residual_prenorm_kernels) / sizeof(dm05_robotwin_suffix_attn_postnorm_residual_prenorm_kernels[0]));
}

CUresult dm05_robotwin_suffix_attn_postnorm_residual_prenorm(CUstream stream, CUdeviceptr attn_ptr, CUdeviceptr suffix_ptr, CUdeviceptr attn_gate_ptr, CUdeviceptr post_norm_weight_ptr, CUdeviceptr mlp_modulation_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_attn_postnorm_residual_prenorm_kernels));
  return dm05_robotwin_suffix_attn_postnorm_residual_prenorm_kernels[algo_id](stream, attn_ptr, suffix_ptr, attn_gate_ptr, post_norm_weight_ptr, mlp_modulation_ptr, residual_ptr, mlp_input_ptr);
}

void load_dm05_robotwin_suffix_attn_postnorm_residual_prenorm(void){
  load_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3();
}

void unload_dm05_robotwin_suffix_attn_postnorm_residual_prenorm(void){
  unload_dm05_robotwin_suffix_attn_postnorm_residual_prenorm_3072x1x3072x1x50x50x1024x1em06x1em06x1024_warps8xstages3();
}


CUresult dm05_robotwin_suffix_attn_postnorm_residual_prenorm_default(CUstream stream, CUdeviceptr attn_ptr, CUdeviceptr suffix_ptr, CUdeviceptr attn_gate_ptr, CUdeviceptr post_norm_weight_ptr, CUdeviceptr mlp_modulation_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr){
  return dm05_robotwin_suffix_attn_postnorm_residual_prenorm(stream, attn_ptr, suffix_ptr, attn_gate_ptr, post_norm_weight_ptr, mlp_modulation_ptr, residual_ptr, mlp_input_ptr, 0);
}

#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3
CUresult dm05_prefix_post_ffn_norm_residual_b704_72633c82_0d1d2d3d4567(CUstream stream, CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr);

CUresult dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3(CUstream stream, CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr){
  if ((mlp_out_ptr % 16 == 0) && (residual_ptr % 16 == 0) && (post_ffn_norm_weight_ptr % 16 == 0) && (layer_out_ptr % 16 == 0))
    return dm05_prefix_post_ffn_norm_residual_b704_72633c82_0d1d2d3d4567(stream, mlp_out_ptr, residual_ptr, post_ffn_norm_weight_ptr, layer_out_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3
void load_dm05_prefix_post_ffn_norm_residual_b704_72633c82_0d1d2d3d4567();
void load_dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3() {
  load_dm05_prefix_post_ffn_norm_residual_b704_72633c82_0d1d2d3d4567();
}

// unload for: dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3
void unload_dm05_prefix_post_ffn_norm_residual_b704_72633c82_0d1d2d3d4567();
void unload_dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3() {
  unload_dm05_prefix_post_ffn_norm_residual_b704_72633c82_0d1d2d3d4567();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr);
kernel_func_t dm05_prefix_post_ffn_norm_residual_b704_kernels[] = {
  dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3,
};

int dm05_prefix_post_ffn_norm_residual_b704_get_num_algos(void){
  return (int)(sizeof(dm05_prefix_post_ffn_norm_residual_b704_kernels) / sizeof(dm05_prefix_post_ffn_norm_residual_b704_kernels[0]));
}

CUresult dm05_prefix_post_ffn_norm_residual_b704(CUstream stream, CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_prefix_post_ffn_norm_residual_b704_kernels));
  return dm05_prefix_post_ffn_norm_residual_b704_kernels[algo_id](stream, mlp_out_ptr, residual_ptr, post_ffn_norm_weight_ptr, layer_out_ptr);
}

void load_dm05_prefix_post_ffn_norm_residual_b704(void){
  load_dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3();
}

void unload_dm05_prefix_post_ffn_norm_residual_b704(void){
  unload_dm05_prefix_post_ffn_norm_residual_b704_704x2560x1em06x1024_warps8xstages3();
}


CUresult dm05_prefix_post_ffn_norm_residual_b704_default(CUstream stream, CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr){
  return dm05_prefix_post_ffn_norm_residual_b704(stream, mlp_out_ptr, residual_ptr, post_ffn_norm_weight_ptr, layer_out_ptr, 0);
}

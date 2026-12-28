#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3
CUresult dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);

CUresult dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr){
  if ((linear_update_ptr % 16 == 0) && (bias_ptr % 16 == 0) && (action_mask_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456(stream, linear_update_ptr, bias_ptr, action_mask_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3
void load_dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456();
void load_dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3() {
  load_dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456();
}

// unload for: dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3
void unload_dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456();
void unload_dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3() {
  unload_dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_robotwin_action_euler_bias_mask_kernels[] = {
  dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3,
};

int dm05_robotwin_action_euler_bias_mask_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_action_euler_bias_mask_kernels) / sizeof(dm05_robotwin_action_euler_bias_mask_kernels[0]));
}

CUresult dm05_robotwin_action_euler_bias_mask(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_action_euler_bias_mask_kernels));
  return dm05_robotwin_action_euler_bias_mask_kernels[algo_id](stream, linear_update_ptr, bias_ptr, action_mask_ptr, output_ptr);
}

void load_dm05_robotwin_action_euler_bias_mask(void){
  load_dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3();
}

void unload_dm05_robotwin_action_euler_bias_mask(void){
  unload_dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3();
}


CUresult dm05_robotwin_action_euler_bias_mask_default(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr){
  return dm05_robotwin_action_euler_bias_mask(stream, linear_update_ptr, bias_ptr, action_mask_ptr, output_ptr, 0);
}

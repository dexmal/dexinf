#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3
CUresult dm05_robotwin_action_snapflow_update_d12a7b2b_0d1d2d3d4d5678(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);

CUresult dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr){
  if ((linear_velocity_ptr % 16 == 0) && (bias_ptr % 16 == 0) && (current_action_ptr % 16 == 0) && (action_mask_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_robotwin_action_snapflow_update_d12a7b2b_0d1d2d3d4d5678(stream, linear_velocity_ptr, bias_ptr, current_action_ptr, action_mask_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3
void load_dm05_robotwin_action_snapflow_update_d12a7b2b_0d1d2d3d4d5678();
void load_dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3() {
  load_dm05_robotwin_action_snapflow_update_d12a7b2b_0d1d2d3d4d5678();
}

// unload for: dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3
void unload_dm05_robotwin_action_snapflow_update_d12a7b2b_0d1d2d3d4d5678();
void unload_dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3() {
  unload_dm05_robotwin_action_snapflow_update_d12a7b2b_0d1d2d3d4d5678();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_robotwin_action_snapflow_update_kernels[] = {
  dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3,
};

int dm05_robotwin_action_snapflow_update_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_action_snapflow_update_kernels) / sizeof(dm05_robotwin_action_snapflow_update_kernels[0]));
}

CUresult dm05_robotwin_action_snapflow_update(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_action_snapflow_update_kernels));
  return dm05_robotwin_action_snapflow_update_kernels[algo_id](stream, linear_velocity_ptr, bias_ptr, current_action_ptr, action_mask_ptr, output_ptr);
}

void load_dm05_robotwin_action_snapflow_update(void){
  load_dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3();
}

void unload_dm05_robotwin_action_snapflow_update(void){
  unload_dm05_robotwin_action_snapflow_update_50x32x20p0x2048_warps4xstages3();
}


CUresult dm05_robotwin_action_snapflow_update_default(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr){
  return dm05_robotwin_action_snapflow_update(stream, linear_velocity_ptr, bias_ptr, current_action_ptr, action_mask_ptr, output_ptr, 0);
}

#include <cuda.h>

CUresult dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);
void load_dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3();
void unload_dm05_robotwin_action_euler_bias_mask_50x32x2048_warps4xstages3();

int dm05_robotwin_action_euler_bias_mask_get_num_algos(void);

CUresult dm05_robotwin_action_euler_bias_mask_default(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);
CUresult dm05_robotwin_action_euler_bias_mask(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_robotwin_action_euler_bias_mask();
void unload_dm05_robotwin_action_euler_bias_mask();

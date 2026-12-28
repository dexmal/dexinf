#include <cuda.h>

CUresult dm05_action_snapflow_update_10x32x20p0x512_warps4xstages3(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);
void load_dm05_action_snapflow_update_10x32x20p0x512_warps4xstages3();
void unload_dm05_action_snapflow_update_10x32x20p0x512_warps4xstages3();

int dm05_action_snapflow_update_get_num_algos(void);

CUresult dm05_action_snapflow_update_default(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);
CUresult dm05_action_snapflow_update(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_action_snapflow_update();
void unload_dm05_action_snapflow_update();

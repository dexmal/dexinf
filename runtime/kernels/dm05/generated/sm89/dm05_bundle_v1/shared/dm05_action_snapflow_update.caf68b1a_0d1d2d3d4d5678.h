#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_action_snapflow_update_caf68b1a_0d1d2d3d4d5678(void);
void load_dm05_action_snapflow_update_caf68b1a_0d1d2d3d4d5678(void);
// tt-linker: dm05_action_snapflow_update_caf68b1a_0d1d2d3d4d5678:CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr:10x32x20.0x512_warps4xstages3
CUresult dm05_action_snapflow_update_caf68b1a_0d1d2d3d4d5678(CUstream stream, CUdeviceptr linear_velocity_ptr, CUdeviceptr bias_ptr, CUdeviceptr current_action_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);

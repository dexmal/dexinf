#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456(void);
void load_dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456(void);
// tt-linker: dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456:CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr:50x32x2048_warps4xstages3
CUresult dm05_robotwin_action_euler_bias_mask_2b0e2430_0d1d2d3d456(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);

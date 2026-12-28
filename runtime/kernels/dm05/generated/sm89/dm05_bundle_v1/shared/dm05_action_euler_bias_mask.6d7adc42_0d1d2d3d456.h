#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_action_euler_bias_mask_6d7adc42_0d1d2d3d456(void);
void load_dm05_action_euler_bias_mask_6d7adc42_0d1d2d3d456(void);
// tt-linker: dm05_action_euler_bias_mask_6d7adc42_0d1d2d3d456:CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr:10x32x512_warps4xstages3
CUresult dm05_action_euler_bias_mask_6d7adc42_0d1d2d3d456(CUstream stream, CUdeviceptr linear_update_ptr, CUdeviceptr bias_ptr, CUdeviceptr action_mask_ptr, CUdeviceptr output_ptr);

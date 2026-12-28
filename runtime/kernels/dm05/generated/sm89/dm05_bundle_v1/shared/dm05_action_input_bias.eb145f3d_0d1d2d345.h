#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_action_input_bias_eb145f3d_0d1d2d345(void);
void load_dm05_action_input_bias_eb145f3d_0d1d2d345(void);
// tt-linker: dm05_action_input_bias_eb145f3d_0d1d2d345:CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr:10x1024x1024_warps8xstages3
CUresult dm05_action_input_bias_eb145f3d_0d1d2d345(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);

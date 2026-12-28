#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678(void);
void load_dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678(void);
// tt-linker: dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678:CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr:50x4096x1024x16x64x64_warps4xstages4
CUresult dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr);

#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314(void);
void load_dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314(void);
// tt-linker: dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314:CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr:1x1024x50x1074x1074x8x4x256x16x64x32_warps4xstages4
CUresult dm05_robotwin_suffix_attn_value_b1024_4970b790_0d1d2d3d4567891011121314(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr);

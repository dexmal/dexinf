#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_suffix_mlp_down_0fdf953b_0d1d2d345678(void);
void load_dm05_suffix_mlp_down_0fdf953b_0d1d2d345678(void);
// tt-linker: dm05_suffix_mlp_down_0fdf953b_0d1d2d345678:CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr:10x4096x1024x16x32x256_warps4xstages4
CUresult dm05_suffix_mlp_down_0fdf953b_0d1d2d345678(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr);

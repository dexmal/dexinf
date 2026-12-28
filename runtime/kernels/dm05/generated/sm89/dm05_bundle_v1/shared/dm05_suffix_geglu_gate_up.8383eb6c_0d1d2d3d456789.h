#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_suffix_geglu_gate_up_8383eb6c_0d1d2d3d456789(void);
void load_dm05_suffix_geglu_gate_up_8383eb6c_0d1d2d3d456789(void);
// tt-linker: dm05_suffix_geglu_gate_up_8383eb6c_0d1d2d3d456789:CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr:10x1024x4096x8x64x32_warps4xstages4
CUresult dm05_suffix_geglu_gate_up_8383eb6c_0d1d2d3d456789(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr);

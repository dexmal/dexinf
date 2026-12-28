#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_qkv_qknorm_rope_b1024_8781de32_0d1d2d3d4d5d6d7d8910111213141516(void);
void load_dm05_prefix_qkv_qknorm_rope_b1024_8781de32_0d1d2d3d4d5d6d7d8910111213141516(void);
// tt-linker: dm05_prefix_qkv_qknorm_rope_b1024_8781de32_0d1d2d3d4d5d6d7d8910111213141516:CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr:1024x1x1024x256x8x4x4096x1e-06x256_warps8xstages3
CUresult dm05_prefix_qkv_qknorm_rope_b1024_8781de32_0d1d2d3d4d5d6d7d8910111213141516(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr);

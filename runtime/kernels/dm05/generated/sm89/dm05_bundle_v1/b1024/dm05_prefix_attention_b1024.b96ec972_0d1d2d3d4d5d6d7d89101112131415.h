#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415(void);
void load_dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415(void);
// tt-linker: dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415:CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr:1024x256x8x4x16x32x128x128_warps4xstages1
CUresult dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr);

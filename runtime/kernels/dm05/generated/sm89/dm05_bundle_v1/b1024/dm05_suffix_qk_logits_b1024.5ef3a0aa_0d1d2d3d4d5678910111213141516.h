#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_suffix_qk_logits_b1024_5ef3a0aa_0d1d2d3d4d5678910111213141516(void);
void load_dm05_suffix_qk_logits_b1024_5ef3a0aa_0d1d2d3d4d5678910111213141516(void);
// tt-linker: dm05_suffix_qk_logits_b1024_5ef3a0aa_0d1d2d3d4d5678910111213141516:CUdeviceptr query_ptr, CUdeviceptr prefix_key_ptr, CUdeviceptr suffix_key_ptr, CUdeviceptr prefix_visible_mask_ptr, CUdeviceptr logits_ptr:1x1024x10x1034x1034x8x4x256x0.0625x16x32x64_warps4xstages4
CUresult dm05_suffix_qk_logits_b1024_5ef3a0aa_0d1d2d3d4d5678910111213141516(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr prefix_key_ptr, CUdeviceptr suffix_key_ptr, CUdeviceptr prefix_visible_mask_ptr, CUdeviceptr logits_ptr);

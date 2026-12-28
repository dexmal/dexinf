#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_suffix_attn_postnorm_residual_prenorm_cb960738_0d1d2d3d4d5d6d78910111213141516(void);
void load_dm05_suffix_attn_postnorm_residual_prenorm_cb960738_0d1d2d3d4d5d6d78910111213141516(void);
// tt-linker: dm05_suffix_attn_postnorm_residual_prenorm_cb960738_0d1d2d3d4d5d6d78910111213141516:CUdeviceptr attn_ptr, CUdeviceptr suffix_ptr, CUdeviceptr attn_gate_ptr, CUdeviceptr post_norm_weight_ptr, CUdeviceptr mlp_modulation_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr:3072x1x3072x1x10x10x1024x1e-06x1e-06x1024_warps8xstages3
CUresult dm05_suffix_attn_postnorm_residual_prenorm_cb960738_0d1d2d3d4d5d6d78910111213141516(CUstream stream, CUdeviceptr attn_ptr, CUdeviceptr suffix_ptr, CUdeviceptr attn_gate_ptr, CUdeviceptr post_norm_weight_ptr, CUdeviceptr mlp_modulation_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr);

#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_post_ffn_norm_residual_b1024_3d321486_0d1d2d3d4567(void);
void load_dm05_prefix_post_ffn_norm_residual_b1024_3d321486_0d1d2d3d4567(void);
// tt-linker: dm05_prefix_post_ffn_norm_residual_b1024_3d321486_0d1d2d3d4567:CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr:1024x2560x1e-06x1024_warps8xstages3
CUresult dm05_prefix_post_ffn_norm_residual_b1024_3d321486_0d1d2d3d4567(CUstream stream, CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr);

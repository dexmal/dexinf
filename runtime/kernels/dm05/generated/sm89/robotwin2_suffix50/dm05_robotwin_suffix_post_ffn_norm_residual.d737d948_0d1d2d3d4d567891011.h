#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_robotwin_suffix_post_ffn_norm_residual_d737d948_0d1d2d3d4d567891011(void);
void load_dm05_robotwin_suffix_post_ffn_norm_residual_d737d948_0d1d2d3d4d567891011(void);
// tt-linker: dm05_robotwin_suffix_post_ffn_norm_residual_d737d948_0d1d2d3d4d567891011:CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_gate_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr:3072x1x50x50x1024x1e-06x1024_warps8xstages3
CUresult dm05_robotwin_suffix_post_ffn_norm_residual_d737d948_0d1d2d3d4d567891011(CUstream stream, CUdeviceptr mlp_out_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_gate_ptr, CUdeviceptr post_ffn_norm_weight_ptr, CUdeviceptr layer_out_ptr);

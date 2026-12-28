#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910(void);
void load_dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910(void);
// tt-linker: dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910:CUdeviceptr attn_embeds_ptr, CUdeviceptr hidden_states_ptr, CUdeviceptr post_attention_weight_ptr, CUdeviceptr pre_feedforward_weight_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr:1024x2560x1e-06x1e-06x1024_warps8xstages3
CUresult dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910(CUstream stream, CUdeviceptr attn_embeds_ptr, CUdeviceptr hidden_states_ptr, CUdeviceptr post_attention_weight_ptr, CUdeviceptr pre_feedforward_weight_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr);

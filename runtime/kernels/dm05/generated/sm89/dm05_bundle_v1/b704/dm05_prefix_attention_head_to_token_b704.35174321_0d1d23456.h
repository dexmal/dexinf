#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456(void);
void load_dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456(void);
// tt-linker: dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456:CUdeviceptr input_ptr, CUdeviceptr output_ptr:704x256x8x1441792x1024_warps8xstages1
CUresult dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);

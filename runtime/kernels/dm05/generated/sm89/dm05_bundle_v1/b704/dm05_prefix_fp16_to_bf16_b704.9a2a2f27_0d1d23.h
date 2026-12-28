#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_fp16_to_bf16_b704_9a2a2f27_0d1d23(void);
void load_dm05_prefix_fp16_to_bf16_b704_9a2a2f27_0d1d23(void);
// tt-linker: dm05_prefix_fp16_to_bf16_b704_9a2a2f27_0d1d23:CUdeviceptr input_ptr, CUdeviceptr output_ptr:1802240x1024_warps8xstages3
CUresult dm05_prefix_fp16_to_bf16_b704_9a2a2f27_0d1d23(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);

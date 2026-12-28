#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_bf16_to_fp16_b576_0e7951be_0d1d23(void);
void load_dm05_prefix_bf16_to_fp16_b576_0e7951be_0d1d23(void);
// tt-linker: dm05_prefix_bf16_to_fp16_b576_0e7951be_0d1d23:CUdeviceptr input_ptr, CUdeviceptr output_ptr:1474560x1024_warps8xstages3
CUresult dm05_prefix_bf16_to_fp16_b576_0e7951be_0d1d23(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);

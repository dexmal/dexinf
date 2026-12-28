#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_suffix_softmax_b704_5209fac5_0d1d2345678(void);
void load_dm05_suffix_softmax_b704_5209fac5_0d1d2345678(void);
// tt-linker: dm05_suffix_softmax_b704_5209fac5_0d1d2345678:CUdeviceptr logits_ptr, CUdeviceptr probs_ptr:1x10x714x714x8x2x1024_warps8xstages3
CUresult dm05_suffix_softmax_b704_5209fac5_0d1d2345678(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);

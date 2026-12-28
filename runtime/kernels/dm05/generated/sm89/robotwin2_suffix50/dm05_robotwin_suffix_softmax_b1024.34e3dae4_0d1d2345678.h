#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_robotwin_suffix_softmax_b1024_34e3dae4_0d1d2345678(void);
void load_dm05_robotwin_suffix_softmax_b1024_34e3dae4_0d1d2345678(void);
// tt-linker: dm05_robotwin_suffix_softmax_b1024_34e3dae4_0d1d2345678:CUdeviceptr logits_ptr, CUdeviceptr probs_ptr:1x50x1074x1074x8x4x2048_warps8xstages3
CUresult dm05_robotwin_suffix_softmax_b1024_34e3dae4_0d1d2345678(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);

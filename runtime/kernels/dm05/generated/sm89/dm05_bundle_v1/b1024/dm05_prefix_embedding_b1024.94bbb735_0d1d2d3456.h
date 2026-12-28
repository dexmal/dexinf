#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456(void);
void load_dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456(void);
// tt-linker: dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456:CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr:1024x262208x2560x1024_warps8xstages3
CUresult dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr);

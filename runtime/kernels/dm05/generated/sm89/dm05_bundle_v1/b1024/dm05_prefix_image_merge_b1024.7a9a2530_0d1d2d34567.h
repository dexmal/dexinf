#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567(void);
void load_dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567(void);
// tt-linker: dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567:CUdeviceptr input_ids_ptr, CUdeviceptr image_features_ptr, CUdeviceptr inputs_embeds_ptr:262144x1024x2560x1024x1024_warps8xstages3
CUresult dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr image_features_ptr, CUdeviceptr inputs_embeds_ptr);

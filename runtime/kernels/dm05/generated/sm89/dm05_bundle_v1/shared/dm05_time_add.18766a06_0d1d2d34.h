#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_time_add_18766a06_0d1d2d34(void);
void load_dm05_time_add_18766a06_0d1d2d34(void);
// tt-linker: dm05_time_add_18766a06_0d1d2d34:CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr:10240x1024_warps8xstages3
CUresult dm05_time_add_18766a06_0d1d2d34(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr);

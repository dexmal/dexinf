#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_modulation_bias_3f5065db_0d1d2d345(void);
void load_dm05_modulation_bias_3f5065db_0d1d2d345(void);
// tt-linker: dm05_modulation_bias_3f5065db_0d1d2d345:CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr:10x3072x4096_warps8xstages3
CUresult dm05_modulation_bias_3f5065db_0d1d2d345(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);

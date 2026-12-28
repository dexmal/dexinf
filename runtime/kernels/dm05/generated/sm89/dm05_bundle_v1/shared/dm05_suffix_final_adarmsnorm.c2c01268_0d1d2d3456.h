#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_suffix_final_adarmsnorm_c2c01268_0d1d2d3456(void);
void load_dm05_suffix_final_adarmsnorm_c2c01268_0d1d2d3456(void);
// tt-linker: dm05_suffix_final_adarmsnorm_c2c01268_0d1d2d3456:CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr:10x1024x1e-06x1024_warps8xstages3
CUresult dm05_suffix_final_adarmsnorm_c2c01268_0d1d2d3456(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr);

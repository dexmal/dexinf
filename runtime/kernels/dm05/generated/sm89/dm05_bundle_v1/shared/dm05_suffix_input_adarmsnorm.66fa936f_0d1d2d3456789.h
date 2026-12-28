#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_dm05_suffix_input_adarmsnorm_66fa936f_0d1d2d3456789(void);
void load_dm05_suffix_input_adarmsnorm_66fa936f_0d1d2d3456789(void);
// tt-linker: dm05_suffix_input_adarmsnorm_66fa936f_0d1d2d3456789:CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr:3072x1x10x10x1024x1e-06x1024_warps8xstages3
CUresult dm05_suffix_input_adarmsnorm_66fa936f_0d1d2d3456789(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr);

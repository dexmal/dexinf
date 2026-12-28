#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3
CUresult dm05_robotwin_suffix_final_adarmsnorm_7d25e985_0d1d2d3456(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr);

CUresult dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr){
  if ((input_ptr % 16 == 0) && (modulation_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_robotwin_suffix_final_adarmsnorm_7d25e985_0d1d2d3456(stream, input_ptr, modulation_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3
void load_dm05_robotwin_suffix_final_adarmsnorm_7d25e985_0d1d2d3456();
void load_dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3() {
  load_dm05_robotwin_suffix_final_adarmsnorm_7d25e985_0d1d2d3456();
}

// unload for: dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3
void unload_dm05_robotwin_suffix_final_adarmsnorm_7d25e985_0d1d2d3456();
void unload_dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3() {
  unload_dm05_robotwin_suffix_final_adarmsnorm_7d25e985_0d1d2d3456();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_robotwin_suffix_final_adarmsnorm_kernels[] = {
  dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3,
};

int dm05_robotwin_suffix_final_adarmsnorm_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_final_adarmsnorm_kernels) / sizeof(dm05_robotwin_suffix_final_adarmsnorm_kernels[0]));
}

CUresult dm05_robotwin_suffix_final_adarmsnorm(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_final_adarmsnorm_kernels));
  return dm05_robotwin_suffix_final_adarmsnorm_kernels[algo_id](stream, input_ptr, modulation_ptr, output_ptr);
}

void load_dm05_robotwin_suffix_final_adarmsnorm(void){
  load_dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3();
}

void unload_dm05_robotwin_suffix_final_adarmsnorm(void){
  unload_dm05_robotwin_suffix_final_adarmsnorm_50x1024x1em06x1024_warps8xstages3();
}


CUresult dm05_robotwin_suffix_final_adarmsnorm_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr){
  return dm05_robotwin_suffix_final_adarmsnorm(stream, input_ptr, modulation_ptr, output_ptr, 0);
}

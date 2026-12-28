#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3
CUresult dm05_robotwin_suffix_input_adarmsnorm_6f4b48dc_0d1d2d3456789(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr);

CUresult dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr){
  if ((x_ptr % 16 == 0) && (modulation_ptr % 16 == 0) && (prenorm_ptr % 16 == 0))
    return dm05_robotwin_suffix_input_adarmsnorm_6f4b48dc_0d1d2d3456789(stream, x_ptr, modulation_ptr, prenorm_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3
void load_dm05_robotwin_suffix_input_adarmsnorm_6f4b48dc_0d1d2d3456789();
void load_dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3() {
  load_dm05_robotwin_suffix_input_adarmsnorm_6f4b48dc_0d1d2d3456789();
}

// unload for: dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3
void unload_dm05_robotwin_suffix_input_adarmsnorm_6f4b48dc_0d1d2d3456789();
void unload_dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3() {
  unload_dm05_robotwin_suffix_input_adarmsnorm_6f4b48dc_0d1d2d3456789();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr);
kernel_func_t dm05_robotwin_suffix_input_adarmsnorm_kernels[] = {
  dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3,
};

int dm05_robotwin_suffix_input_adarmsnorm_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_input_adarmsnorm_kernels) / sizeof(dm05_robotwin_suffix_input_adarmsnorm_kernels[0]));
}

CUresult dm05_robotwin_suffix_input_adarmsnorm(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_input_adarmsnorm_kernels));
  return dm05_robotwin_suffix_input_adarmsnorm_kernels[algo_id](stream, x_ptr, modulation_ptr, prenorm_ptr);
}

void load_dm05_robotwin_suffix_input_adarmsnorm(void){
  load_dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3();
}

void unload_dm05_robotwin_suffix_input_adarmsnorm(void){
  unload_dm05_robotwin_suffix_input_adarmsnorm_3072x1x50x50x1024x1em06x1024_warps8xstages3();
}


CUresult dm05_robotwin_suffix_input_adarmsnorm_default(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr){
  return dm05_robotwin_suffix_input_adarmsnorm(stream, x_ptr, modulation_ptr, prenorm_ptr, 0);
}

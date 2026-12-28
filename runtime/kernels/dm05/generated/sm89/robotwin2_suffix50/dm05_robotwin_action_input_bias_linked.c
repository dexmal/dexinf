#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3
CUresult dm05_robotwin_action_input_bias_a2bd61f6_0d1d2d345(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);

CUresult dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr){
  if ((input_ptr % 16 == 0) && (bias_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_robotwin_action_input_bias_a2bd61f6_0d1d2d345(stream, input_ptr, bias_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3
void load_dm05_robotwin_action_input_bias_a2bd61f6_0d1d2d345();
void load_dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3() {
  load_dm05_robotwin_action_input_bias_a2bd61f6_0d1d2d345();
}

// unload for: dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3
void unload_dm05_robotwin_action_input_bias_a2bd61f6_0d1d2d345();
void unload_dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3() {
  unload_dm05_robotwin_action_input_bias_a2bd61f6_0d1d2d345();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_robotwin_action_input_bias_kernels[] = {
  dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3,
};

int dm05_robotwin_action_input_bias_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_action_input_bias_kernels) / sizeof(dm05_robotwin_action_input_bias_kernels[0]));
}

CUresult dm05_robotwin_action_input_bias(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_action_input_bias_kernels));
  return dm05_robotwin_action_input_bias_kernels[algo_id](stream, input_ptr, bias_ptr, output_ptr);
}

void load_dm05_robotwin_action_input_bias(void){
  load_dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3();
}

void unload_dm05_robotwin_action_input_bias(void){
  unload_dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3();
}


CUresult dm05_robotwin_action_input_bias_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr){
  return dm05_robotwin_action_input_bias(stream, input_ptr, bias_ptr, output_ptr, 0);
}

#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4
CUresult dm05_robotwin_suffix_geglu_gate_up_9aef507a_0d1d2d3d456789(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr);

CUresult dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr){
  if ((x_ptr % 16 == 0) && (gate_weight_ptr % 16 == 0) && (up_weight_ptr % 16 == 0) && (hidden_out_ptr % 16 == 0))
    return dm05_robotwin_suffix_geglu_gate_up_9aef507a_0d1d2d3d456789(stream, x_ptr, gate_weight_ptr, up_weight_ptr, hidden_out_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4
void load_dm05_robotwin_suffix_geglu_gate_up_9aef507a_0d1d2d3d456789();
void load_dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4() {
  load_dm05_robotwin_suffix_geglu_gate_up_9aef507a_0d1d2d3d456789();
}

// unload for: dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4
void unload_dm05_robotwin_suffix_geglu_gate_up_9aef507a_0d1d2d3d456789();
void unload_dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4() {
  unload_dm05_robotwin_suffix_geglu_gate_up_9aef507a_0d1d2d3d456789();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr);
kernel_func_t dm05_robotwin_suffix_geglu_gate_up_kernels[] = {
  dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4,
};

int dm05_robotwin_suffix_geglu_gate_up_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_geglu_gate_up_kernels) / sizeof(dm05_robotwin_suffix_geglu_gate_up_kernels[0]));
}

CUresult dm05_robotwin_suffix_geglu_gate_up(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_geglu_gate_up_kernels));
  return dm05_robotwin_suffix_geglu_gate_up_kernels[algo_id](stream, x_ptr, gate_weight_ptr, up_weight_ptr, hidden_out_ptr);
}

void load_dm05_robotwin_suffix_geglu_gate_up(void){
  load_dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4();
}

void unload_dm05_robotwin_suffix_geglu_gate_up(void){
  unload_dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4();
}


CUresult dm05_robotwin_suffix_geglu_gate_up_default(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr){
  return dm05_robotwin_suffix_geglu_gate_up(stream, x_ptr, gate_weight_ptr, up_weight_ptr, hidden_out_ptr, 0);
}

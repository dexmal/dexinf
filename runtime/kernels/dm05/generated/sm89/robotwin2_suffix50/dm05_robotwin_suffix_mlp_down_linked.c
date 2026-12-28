#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4
CUresult dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr);

CUresult dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr){
  if ((hidden_ptr % 16 == 0) && (down_weight_ptr % 16 == 0) && (out_ptr % 16 == 0))
    return dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678(stream, hidden_ptr, down_weight_ptr, out_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4
void load_dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678();
void load_dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4() {
  load_dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678();
}

// unload for: dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4
void unload_dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678();
void unload_dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4() {
  unload_dm05_robotwin_suffix_mlp_down_8f1dc82d_0d1d2d345678();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr);
kernel_func_t dm05_robotwin_suffix_mlp_down_kernels[] = {
  dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4,
};

int dm05_robotwin_suffix_mlp_down_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_mlp_down_kernels) / sizeof(dm05_robotwin_suffix_mlp_down_kernels[0]));
}

CUresult dm05_robotwin_suffix_mlp_down(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_mlp_down_kernels));
  return dm05_robotwin_suffix_mlp_down_kernels[algo_id](stream, hidden_ptr, down_weight_ptr, out_ptr);
}

void load_dm05_robotwin_suffix_mlp_down(void){
  load_dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4();
}

void unload_dm05_robotwin_suffix_mlp_down(void){
  unload_dm05_robotwin_suffix_mlp_down_50x4096x1024x16x64x64_warps4xstages4();
}


CUresult dm05_robotwin_suffix_mlp_down_default(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr){
  return dm05_robotwin_suffix_mlp_down(stream, hidden_ptr, down_weight_ptr, out_ptr, 0);
}

#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_time_add_10240x1024_warps8xstages3
CUresult dm05_time_add_18766a06_0d1d2d34(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr);

CUresult dm05_time_add_10240x1024_warps8xstages3(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr){
  if ((left_ptr % 16 == 0) && (right_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_time_add_18766a06_0d1d2d34(stream, left_ptr, right_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_time_add_10240x1024_warps8xstages3
void load_dm05_time_add_18766a06_0d1d2d34();
void load_dm05_time_add_10240x1024_warps8xstages3() {
  load_dm05_time_add_18766a06_0d1d2d34();
}

// unload for: dm05_time_add_10240x1024_warps8xstages3
void unload_dm05_time_add_18766a06_0d1d2d34();
void unload_dm05_time_add_10240x1024_warps8xstages3() {
  unload_dm05_time_add_18766a06_0d1d2d34();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_time_add_kernels[] = {
  dm05_time_add_10240x1024_warps8xstages3,
};

int dm05_time_add_get_num_algos(void){
  return (int)(sizeof(dm05_time_add_kernels) / sizeof(dm05_time_add_kernels[0]));
}

CUresult dm05_time_add(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_time_add_kernels));
  return dm05_time_add_kernels[algo_id](stream, left_ptr, right_ptr, output_ptr);
}

void load_dm05_time_add(void){
  load_dm05_time_add_10240x1024_warps8xstages3();
}

void unload_dm05_time_add(void){
  unload_dm05_time_add_10240x1024_warps8xstages3();
}


CUresult dm05_time_add_default(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr){
  return dm05_time_add(stream, left_ptr, right_ptr, output_ptr, 0);
}

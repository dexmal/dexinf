#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3
CUresult dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr);

CUresult dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr){
  if ((input_ids_ptr % 16 == 0) && (embedding_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456(stream, input_ids_ptr, embedding_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3
void load_dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456();
void load_dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3() {
  load_dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456();
}

// unload for: dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3
void unload_dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456();
void unload_dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3() {
  unload_dm05_prefix_embedding_b1024_94bbb735_0d1d2d3456();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_prefix_embedding_b1024_kernels[] = {
  dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3,
};

int dm05_prefix_embedding_b1024_get_num_algos(void){
  return (int)(sizeof(dm05_prefix_embedding_b1024_kernels) / sizeof(dm05_prefix_embedding_b1024_kernels[0]));
}

CUresult dm05_prefix_embedding_b1024(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_prefix_embedding_b1024_kernels));
  return dm05_prefix_embedding_b1024_kernels[algo_id](stream, input_ids_ptr, embedding_ptr, output_ptr);
}

void load_dm05_prefix_embedding_b1024(void){
  load_dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3();
}

void unload_dm05_prefix_embedding_b1024(void){
  unload_dm05_prefix_embedding_b1024_1024x262208x2560x1024_warps8xstages3();
}


CUresult dm05_prefix_embedding_b1024_default(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr embedding_ptr, CUdeviceptr output_ptr){
  return dm05_prefix_embedding_b1024(stream, input_ids_ptr, embedding_ptr, output_ptr, 0);
}

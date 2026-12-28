#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3
CUresult dm05_prefix_fp16_to_bf16_b1024_eb16d8d2_0d1d23(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);

CUresult dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr){
  if ((input_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_prefix_fp16_to_bf16_b1024_eb16d8d2_0d1d23(stream, input_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3
void load_dm05_prefix_fp16_to_bf16_b1024_eb16d8d2_0d1d23();
void load_dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3() {
  load_dm05_prefix_fp16_to_bf16_b1024_eb16d8d2_0d1d23();
}

// unload for: dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3
void unload_dm05_prefix_fp16_to_bf16_b1024_eb16d8d2_0d1d23();
void unload_dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3() {
  unload_dm05_prefix_fp16_to_bf16_b1024_eb16d8d2_0d1d23();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_prefix_fp16_to_bf16_b1024_kernels[] = {
  dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3,
};

int dm05_prefix_fp16_to_bf16_b1024_get_num_algos(void){
  return (int)(sizeof(dm05_prefix_fp16_to_bf16_b1024_kernels) / sizeof(dm05_prefix_fp16_to_bf16_b1024_kernels[0]));
}

CUresult dm05_prefix_fp16_to_bf16_b1024(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_prefix_fp16_to_bf16_b1024_kernels));
  return dm05_prefix_fp16_to_bf16_b1024_kernels[algo_id](stream, input_ptr, output_ptr);
}

void load_dm05_prefix_fp16_to_bf16_b1024(void){
  load_dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3();
}

void unload_dm05_prefix_fp16_to_bf16_b1024(void){
  unload_dm05_prefix_fp16_to_bf16_b1024_2621440x1024_warps8xstages3();
}


CUresult dm05_prefix_fp16_to_bf16_b1024_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr){
  return dm05_prefix_fp16_to_bf16_b1024(stream, input_ptr, output_ptr, 0);
}

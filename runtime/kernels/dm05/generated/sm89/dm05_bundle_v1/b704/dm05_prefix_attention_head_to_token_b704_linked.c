#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1
CUresult dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);

CUresult dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr){
  if ((input_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456(stream, input_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1
void load_dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456();
void load_dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1() {
  load_dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456();
}

// unload for: dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1
void unload_dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456();
void unload_dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1() {
  unload_dm05_prefix_attention_head_to_token_b704_35174321_0d1d23456();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_prefix_attention_head_to_token_b704_kernels[] = {
  dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1,
};

int dm05_prefix_attention_head_to_token_b704_get_num_algos(void){
  return (int)(sizeof(dm05_prefix_attention_head_to_token_b704_kernels) / sizeof(dm05_prefix_attention_head_to_token_b704_kernels[0]));
}

CUresult dm05_prefix_attention_head_to_token_b704(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_prefix_attention_head_to_token_b704_kernels));
  return dm05_prefix_attention_head_to_token_b704_kernels[algo_id](stream, input_ptr, output_ptr);
}

void load_dm05_prefix_attention_head_to_token_b704(void){
  load_dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1();
}

void unload_dm05_prefix_attention_head_to_token_b704(void){
  unload_dm05_prefix_attention_head_to_token_b704_704x256x8x1441792x1024_warps8xstages1();
}


CUresult dm05_prefix_attention_head_to_token_b704_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr){
  return dm05_prefix_attention_head_to_token_b704(stream, input_ptr, output_ptr, 0);
}

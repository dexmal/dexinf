#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1
CUresult dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr);

CUresult dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr){
  if ((query_ptr % 16 == 0) && (key_ptr % 16 == 0) && (value_ptr % 16 == 0) && (key_valid_ptr % 16 == 0) && (token_type_ptr % 16 == 0) && (image_group_ptr % 16 == 0) && (block_metadata_ptr % 16 == 0) && (output_ptr % 16 == 0))
    return dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415(stream, query_ptr, key_ptr, value_ptr, key_valid_ptr, token_type_ptr, image_group_ptr, block_metadata_ptr, output_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1
void load_dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415();
void load_dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1() {
  load_dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415();
}

// unload for: dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1
void unload_dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415();
void unload_dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1() {
  unload_dm05_prefix_attention_b1024_b96ec972_0d1d2d3d4d5d6d7d89101112131415();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr);
kernel_func_t dm05_prefix_attention_b1024_kernels[] = {
  dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1,
};

int dm05_prefix_attention_b1024_get_num_algos(void){
  return (int)(sizeof(dm05_prefix_attention_b1024_kernels) / sizeof(dm05_prefix_attention_b1024_kernels[0]));
}

CUresult dm05_prefix_attention_b1024(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_prefix_attention_b1024_kernels));
  return dm05_prefix_attention_b1024_kernels[algo_id](stream, query_ptr, key_ptr, value_ptr, key_valid_ptr, token_type_ptr, image_group_ptr, block_metadata_ptr, output_ptr);
}

void load_dm05_prefix_attention_b1024(void){
  load_dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1();
}

void unload_dm05_prefix_attention_b1024(void){
  unload_dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1();
}


CUresult dm05_prefix_attention_b1024_default(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr){
  return dm05_prefix_attention_b1024(stream, query_ptr, key_ptr, value_ptr, key_valid_ptr, token_type_ptr, image_group_ptr, block_metadata_ptr, output_ptr, 0);
}

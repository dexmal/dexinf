#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3
CUresult dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr image_features_ptr, CUdeviceptr inputs_embeds_ptr);

CUresult dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr image_features_ptr, CUdeviceptr inputs_embeds_ptr){
  if ((input_ids_ptr % 16 == 0) && (image_features_ptr % 16 == 0) && (inputs_embeds_ptr % 16 == 0))
    return dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567(stream, input_ids_ptr, image_features_ptr, inputs_embeds_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3
void load_dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567();
void load_dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3() {
  load_dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567();
}

// unload for: dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3
void unload_dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567();
void unload_dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3() {
  unload_dm05_prefix_image_merge_b1024_7a9a2530_0d1d2d34567();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr image_features_ptr, CUdeviceptr inputs_embeds_ptr);
kernel_func_t dm05_prefix_image_merge_b1024_kernels[] = {
  dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3,
};

int dm05_prefix_image_merge_b1024_get_num_algos(void){
  return (int)(sizeof(dm05_prefix_image_merge_b1024_kernels) / sizeof(dm05_prefix_image_merge_b1024_kernels[0]));
}

CUresult dm05_prefix_image_merge_b1024(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr image_features_ptr, CUdeviceptr inputs_embeds_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_prefix_image_merge_b1024_kernels));
  return dm05_prefix_image_merge_b1024_kernels[algo_id](stream, input_ids_ptr, image_features_ptr, inputs_embeds_ptr);
}

void load_dm05_prefix_image_merge_b1024(void){
  load_dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3();
}

void unload_dm05_prefix_image_merge_b1024(void){
  unload_dm05_prefix_image_merge_b1024_262144x1024x2560x1024x1024_warps8xstages3();
}


CUresult dm05_prefix_image_merge_b1024_default(CUstream stream, CUdeviceptr input_ids_ptr, CUdeviceptr image_features_ptr, CUdeviceptr inputs_embeds_ptr){
  return dm05_prefix_image_merge_b1024(stream, input_ids_ptr, image_features_ptr, inputs_embeds_ptr, 0);
}

#include <cuda.h>

CUresult dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr);
void load_dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1();
void unload_dm05_prefix_attention_b1024_1024x256x8x4x16x32x128x128_warps4xstages1();

int dm05_prefix_attention_b1024_get_num_algos(void);

CUresult dm05_prefix_attention_b1024_default(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr);
CUresult dm05_prefix_attention_b1024(CUstream stream, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, CUdeviceptr key_valid_ptr, CUdeviceptr token_type_ptr, CUdeviceptr image_group_ptr, CUdeviceptr block_metadata_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_prefix_attention_b1024();
void unload_dm05_prefix_attention_b1024();

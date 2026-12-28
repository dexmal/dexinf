#include <cuda.h>

CUresult dm05_prefix_qkv_qknorm_rope_b1024_1024x1x1024x256x8x4x4096x1em06x256_warps8xstages3(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr);
void load_dm05_prefix_qkv_qknorm_rope_b1024_1024x1x1024x256x8x4x4096x1em06x256_warps8xstages3();
void unload_dm05_prefix_qkv_qknorm_rope_b1024_1024x1x1024x256x8x4x4096x1em06x256_warps8xstages3();

int dm05_prefix_qkv_qknorm_rope_b1024_get_num_algos(void);

CUresult dm05_prefix_qkv_qknorm_rope_b1024_default(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr);
CUresult dm05_prefix_qkv_qknorm_rope_b1024(CUstream stream, CUdeviceptr qkv_ptr, CUdeviceptr q_norm_weight_ptr, CUdeviceptr k_norm_weight_ptr, CUdeviceptr cos_ptr, CUdeviceptr sin_ptr, CUdeviceptr query_ptr, CUdeviceptr key_ptr, CUdeviceptr value_ptr, int algo_id);
void load_dm05_prefix_qkv_qknorm_rope_b1024();
void unload_dm05_prefix_qkv_qknorm_rope_b1024();

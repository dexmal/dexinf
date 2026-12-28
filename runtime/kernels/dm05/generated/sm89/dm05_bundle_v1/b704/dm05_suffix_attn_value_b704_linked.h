#include <cuda.h>

CUresult dm05_suffix_attn_value_b704_1x704x10x714x714x8x4x256x16x64x64_warps4xstages4(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr);
void load_dm05_suffix_attn_value_b704_1x704x10x714x714x8x4x256x16x64x64_warps4xstages4();
void unload_dm05_suffix_attn_value_b704_1x704x10x714x714x8x4x256x16x64x64_warps4xstages4();

int dm05_suffix_attn_value_b704_get_num_algos(void);

CUresult dm05_suffix_attn_value_b704_default(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr);
CUresult dm05_suffix_attn_value_b704(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr, int algo_id);
void load_dm05_suffix_attn_value_b704();
void unload_dm05_suffix_attn_value_b704();

#include <cuda.h>

CUresult dm05_suffix_attn_value_b768_1x768x10x778x778x8x4x256x16x64x64_warps4xstages4(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr);
void load_dm05_suffix_attn_value_b768_1x768x10x778x778x8x4x256x16x64x64_warps4xstages4();
void unload_dm05_suffix_attn_value_b768_1x768x10x778x778x8x4x256x16x64x64_warps4xstages4();

int dm05_suffix_attn_value_b768_get_num_algos(void);

CUresult dm05_suffix_attn_value_b768_default(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr);
CUresult dm05_suffix_attn_value_b768(CUstream stream, CUdeviceptr probs_ptr, CUdeviceptr prefix_value_ptr, CUdeviceptr suffix_value_ptr, CUdeviceptr out_ptr, int algo_id);
void load_dm05_suffix_attn_value_b768();
void unload_dm05_suffix_attn_value_b768();

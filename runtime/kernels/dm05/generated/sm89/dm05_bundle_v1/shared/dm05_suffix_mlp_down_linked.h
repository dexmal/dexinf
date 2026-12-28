#include <cuda.h>

CUresult dm05_suffix_mlp_down_10x4096x1024x16x32x256_warps4xstages4(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr);
void load_dm05_suffix_mlp_down_10x4096x1024x16x32x256_warps4xstages4();
void unload_dm05_suffix_mlp_down_10x4096x1024x16x32x256_warps4xstages4();

int dm05_suffix_mlp_down_get_num_algos(void);

CUresult dm05_suffix_mlp_down_default(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr);
CUresult dm05_suffix_mlp_down(CUstream stream, CUdeviceptr hidden_ptr, CUdeviceptr down_weight_ptr, CUdeviceptr out_ptr, int algo_id);
void load_dm05_suffix_mlp_down();
void unload_dm05_suffix_mlp_down();

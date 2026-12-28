#include <cuda.h>

CUresult dm05_prefix_bf16_to_fp16_b1024_2621440x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);
void load_dm05_prefix_bf16_to_fp16_b1024_2621440x1024_warps8xstages3();
void unload_dm05_prefix_bf16_to_fp16_b1024_2621440x1024_warps8xstages3();

int dm05_prefix_bf16_to_fp16_b1024_get_num_algos(void);

CUresult dm05_prefix_bf16_to_fp16_b1024_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr);
CUresult dm05_prefix_bf16_to_fp16_b1024(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_prefix_bf16_to_fp16_b1024();
void unload_dm05_prefix_bf16_to_fp16_b1024();

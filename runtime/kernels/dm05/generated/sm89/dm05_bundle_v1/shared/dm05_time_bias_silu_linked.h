#include <cuda.h>

CUresult dm05_time_bias_silu_10x1024x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);
void load_dm05_time_bias_silu_10x1024x1024_warps8xstages3();
void unload_dm05_time_bias_silu_10x1024x1024_warps8xstages3();

int dm05_time_bias_silu_get_num_algos(void);

CUresult dm05_time_bias_silu_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);
CUresult dm05_time_bias_silu(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_time_bias_silu();
void unload_dm05_time_bias_silu();

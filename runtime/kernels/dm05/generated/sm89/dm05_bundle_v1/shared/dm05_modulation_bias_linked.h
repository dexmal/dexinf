#include <cuda.h>

CUresult dm05_modulation_bias_10x3072x4096_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);
void load_dm05_modulation_bias_10x3072x4096_warps8xstages3();
void unload_dm05_modulation_bias_10x3072x4096_warps8xstages3();

int dm05_modulation_bias_get_num_algos(void);

CUresult dm05_modulation_bias_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);
CUresult dm05_modulation_bias(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_modulation_bias();
void unload_dm05_modulation_bias();

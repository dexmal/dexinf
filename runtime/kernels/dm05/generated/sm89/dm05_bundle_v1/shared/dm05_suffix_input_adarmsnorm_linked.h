#include <cuda.h>

CUresult dm05_suffix_input_adarmsnorm_3072x1x10x10x1024x1em06x1024_warps8xstages3(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr);
void load_dm05_suffix_input_adarmsnorm_3072x1x10x10x1024x1em06x1024_warps8xstages3();
void unload_dm05_suffix_input_adarmsnorm_3072x1x10x10x1024x1em06x1024_warps8xstages3();

int dm05_suffix_input_adarmsnorm_get_num_algos(void);

CUresult dm05_suffix_input_adarmsnorm_default(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr);
CUresult dm05_suffix_input_adarmsnorm(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr modulation_ptr, CUdeviceptr prenorm_ptr, int algo_id);
void load_dm05_suffix_input_adarmsnorm();
void unload_dm05_suffix_input_adarmsnorm();

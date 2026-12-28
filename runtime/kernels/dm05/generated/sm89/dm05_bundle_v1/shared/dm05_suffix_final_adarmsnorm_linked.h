#include <cuda.h>

CUresult dm05_suffix_final_adarmsnorm_10x1024x1em06x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr);
void load_dm05_suffix_final_adarmsnorm_10x1024x1em06x1024_warps8xstages3();
void unload_dm05_suffix_final_adarmsnorm_10x1024x1em06x1024_warps8xstages3();

int dm05_suffix_final_adarmsnorm_get_num_algos(void);

CUresult dm05_suffix_final_adarmsnorm_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr);
CUresult dm05_suffix_final_adarmsnorm(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr modulation_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_suffix_final_adarmsnorm();
void unload_dm05_suffix_final_adarmsnorm();

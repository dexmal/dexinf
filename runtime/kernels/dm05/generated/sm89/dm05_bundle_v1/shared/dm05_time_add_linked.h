#include <cuda.h>

CUresult dm05_time_add_10240x1024_warps8xstages3(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr);
void load_dm05_time_add_10240x1024_warps8xstages3();
void unload_dm05_time_add_10240x1024_warps8xstages3();

int dm05_time_add_get_num_algos(void);

CUresult dm05_time_add_default(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr);
CUresult dm05_time_add(CUstream stream, CUdeviceptr left_ptr, CUdeviceptr right_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_time_add();
void unload_dm05_time_add();

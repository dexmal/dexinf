#include <cuda.h>

CUresult dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr);
void load_dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4();
void unload_dm05_robotwin_suffix_geglu_gate_up_50x1024x4096x16x64x32_warps4xstages4();

int dm05_robotwin_suffix_geglu_gate_up_get_num_algos(void);

CUresult dm05_robotwin_suffix_geglu_gate_up_default(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr);
CUresult dm05_robotwin_suffix_geglu_gate_up(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr gate_weight_ptr, CUdeviceptr up_weight_ptr, CUdeviceptr hidden_out_ptr, int algo_id);
void load_dm05_robotwin_suffix_geglu_gate_up();
void unload_dm05_robotwin_suffix_geglu_gate_up();

#include <cuda.h>

CUresult dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);
void load_dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3();
void unload_dm05_robotwin_action_input_bias_50x1024x1024_warps8xstages3();

int dm05_robotwin_action_input_bias_get_num_algos(void);

CUresult dm05_robotwin_action_input_bias_default(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr);
CUresult dm05_robotwin_action_input_bias(CUstream stream, CUdeviceptr input_ptr, CUdeviceptr bias_ptr, CUdeviceptr output_ptr, int algo_id);
void load_dm05_robotwin_action_input_bias();
void unload_dm05_robotwin_action_input_bias();

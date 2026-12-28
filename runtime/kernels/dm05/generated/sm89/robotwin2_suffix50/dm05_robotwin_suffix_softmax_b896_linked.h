#include <cuda.h>

CUresult dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);
void load_dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3();
void unload_dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3();

int dm05_robotwin_suffix_softmax_b896_get_num_algos(void);

CUresult dm05_robotwin_suffix_softmax_b896_default(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);
CUresult dm05_robotwin_suffix_softmax_b896(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr, int algo_id);
void load_dm05_robotwin_suffix_softmax_b896();
void unload_dm05_robotwin_suffix_softmax_b896();

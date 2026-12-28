#include <cuda.h>

CUresult dm05_suffix_softmax_b768_1x10x778x778x8x2x1024_warps8xstages3(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);
void load_dm05_suffix_softmax_b768_1x10x778x778x8x2x1024_warps8xstages3();
void unload_dm05_suffix_softmax_b768_1x10x778x778x8x2x1024_warps8xstages3();

int dm05_suffix_softmax_b768_get_num_algos(void);

CUresult dm05_suffix_softmax_b768_default(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);
CUresult dm05_suffix_softmax_b768(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr, int algo_id);
void load_dm05_suffix_softmax_b768();
void unload_dm05_suffix_softmax_b768();

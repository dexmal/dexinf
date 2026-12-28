#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3
CUresult dm05_robotwin_suffix_softmax_b896_4cbdae52_0d1d2345678(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);

CUresult dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr){
  if ((logits_ptr % 16 == 0) && (probs_ptr % 16 == 0))
    return dm05_robotwin_suffix_softmax_b896_4cbdae52_0d1d2345678(stream, logits_ptr, probs_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3
void load_dm05_robotwin_suffix_softmax_b896_4cbdae52_0d1d2345678();
void load_dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3() {
  load_dm05_robotwin_suffix_softmax_b896_4cbdae52_0d1d2345678();
}

// unload for: dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3
void unload_dm05_robotwin_suffix_softmax_b896_4cbdae52_0d1d2345678();
void unload_dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3() {
  unload_dm05_robotwin_suffix_softmax_b896_4cbdae52_0d1d2345678();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr);
kernel_func_t dm05_robotwin_suffix_softmax_b896_kernels[] = {
  dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3,
};

int dm05_robotwin_suffix_softmax_b896_get_num_algos(void){
  return (int)(sizeof(dm05_robotwin_suffix_softmax_b896_kernels) / sizeof(dm05_robotwin_suffix_softmax_b896_kernels[0]));
}

CUresult dm05_robotwin_suffix_softmax_b896(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_robotwin_suffix_softmax_b896_kernels));
  return dm05_robotwin_suffix_softmax_b896_kernels[algo_id](stream, logits_ptr, probs_ptr);
}

void load_dm05_robotwin_suffix_softmax_b896(void){
  load_dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3();
}

void unload_dm05_robotwin_suffix_softmax_b896(void){
  unload_dm05_robotwin_suffix_softmax_b896_1x50x946x946x8x4x1024_warps8xstages3();
}


CUresult dm05_robotwin_suffix_softmax_b896_default(CUstream stream, CUdeviceptr logits_ptr, CUdeviceptr probs_ptr){
  return dm05_robotwin_suffix_softmax_b896(stream, logits_ptr, probs_ptr, 0);
}

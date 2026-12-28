#include <cuda.h>
#include <stdint.h>
#include <assert.h>

// launcher for: dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3
CUresult dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910(CUstream stream, CUdeviceptr attn_embeds_ptr, CUdeviceptr hidden_states_ptr, CUdeviceptr post_attention_weight_ptr, CUdeviceptr pre_feedforward_weight_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr);

CUresult dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3(CUstream stream, CUdeviceptr attn_embeds_ptr, CUdeviceptr hidden_states_ptr, CUdeviceptr post_attention_weight_ptr, CUdeviceptr pre_feedforward_weight_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr){
  if ((attn_embeds_ptr % 16 == 0) && (hidden_states_ptr % 16 == 0) && (post_attention_weight_ptr % 16 == 0) && (pre_feedforward_weight_ptr % 16 == 0) && (residual_ptr % 16 == 0) && (mlp_input_ptr % 16 == 0))
    return dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910(stream, attn_embeds_ptr, hidden_states_ptr, post_attention_weight_ptr, pre_feedforward_weight_ptr, residual_ptr, mlp_input_ptr);

  return CUDA_ERROR_INVALID_VALUE;
}

// load for: dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3
void load_dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910();
void load_dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3() {
  load_dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910();
}

// unload for: dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3
void unload_dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910();
void unload_dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3() {
  unload_dm05_prefix_attn_postnorm_residual_prenorm_b1024_4877a109_0d1d2d3d4d5d678910();
}

typedef CUresult (*kernel_func_t)(CUstream stream, CUdeviceptr attn_embeds_ptr, CUdeviceptr hidden_states_ptr, CUdeviceptr post_attention_weight_ptr, CUdeviceptr pre_feedforward_weight_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr);
kernel_func_t dm05_prefix_attn_postnorm_residual_prenorm_b1024_kernels[] = {
  dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3,
};

int dm05_prefix_attn_postnorm_residual_prenorm_b1024_get_num_algos(void){
  return (int)(sizeof(dm05_prefix_attn_postnorm_residual_prenorm_b1024_kernels) / sizeof(dm05_prefix_attn_postnorm_residual_prenorm_b1024_kernels[0]));
}

CUresult dm05_prefix_attn_postnorm_residual_prenorm_b1024(CUstream stream, CUdeviceptr attn_embeds_ptr, CUdeviceptr hidden_states_ptr, CUdeviceptr post_attention_weight_ptr, CUdeviceptr pre_feedforward_weight_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr, int algo_id){
  assert (algo_id < (int)sizeof(dm05_prefix_attn_postnorm_residual_prenorm_b1024_kernels));
  return dm05_prefix_attn_postnorm_residual_prenorm_b1024_kernels[algo_id](stream, attn_embeds_ptr, hidden_states_ptr, post_attention_weight_ptr, pre_feedforward_weight_ptr, residual_ptr, mlp_input_ptr);
}

void load_dm05_prefix_attn_postnorm_residual_prenorm_b1024(void){
  load_dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3();
}

void unload_dm05_prefix_attn_postnorm_residual_prenorm_b1024(void){
  unload_dm05_prefix_attn_postnorm_residual_prenorm_b1024_1024x2560x1em06x1em06x1024_warps8xstages3();
}


CUresult dm05_prefix_attn_postnorm_residual_prenorm_b1024_default(CUstream stream, CUdeviceptr attn_embeds_ptr, CUdeviceptr hidden_states_ptr, CUdeviceptr post_attention_weight_ptr, CUdeviceptr pre_feedforward_weight_ptr, CUdeviceptr residual_ptr, CUdeviceptr mlp_input_ptr){
  return dm05_prefix_attn_postnorm_residual_prenorm_b1024(stream, attn_embeds_ptr, hidden_states_ptr, post_attention_weight_ptr, pre_feedforward_weight_ptr, residual_ptr, mlp_input_ptr, 0);
}

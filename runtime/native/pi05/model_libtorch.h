#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Descriptor data is borrowed only during create; constructors copy weights.
typedef struct {
  const char* name;
  const uint16_t* data;
  size_t elements;
  const int64_t* shape;
  size_t rank;
} Pi05Bf16Weight;

// Mixed-dtype descriptor used by trained PI0.5 exports. Descriptor storage is
// borrowed only during create; constructors copy every required tensor.
enum Pi05WeightDtype {
  PI05_WEIGHT_BF16 = 1,
  PI05_WEIGHT_F32 = 2,
};
typedef struct {
  const char* name;
  const void* data;
  size_t elements;
  const int64_t* shape;
  size_t rank;
  uint32_t dtype;
} Pi05Weight;

enum Pi05SamplingMode {
  PI05_SAMPLING_LEGACY_EULER_T10 = 0,
  PI05_SAMPLING_RAW_EULER_N1 = 1,
  PI05_SAMPLING_SNAPFLOW1 = 2,
  PI05_SAMPLING_RAW_EULER_STEPS = 3,
};
typedef struct {
  uint32_t abi_version;
  uint32_t struct_size;
  uint32_t mode;
  uint32_t diffusion_steps;
  float target_time;
  float velocity_clip;
} Pi05SamplingConfig;

int pi05_model_create(const char* vision_artifact, int device,
                      const Pi05Bf16Weight* weights, size_t count, void** handle);
// Explicit sampling/mixed-dtype entry point. Supported exact contracts are:
// legacy Euler T10, raw undistilled Euler N1, explicit raw Euler N1..N10,
// and trained SnapFlow N1.
int pi05_model_create_configured(const char* vision_artifact, int device,
                                 const Pi05Weight* weights, size_t count,
                                 const Pi05SamplingConfig* sampling,
                                 void** handle);
// Three prepared CPU FP32 NCHW images, 200 int32 tokens and binary mask,
// and supplied FP32 noise[10,32]. Output is normalized FP32[10,32].
// Image-slot mask is fixed to true,true,false for this pi05_libero contract.
int pi05_model_forward(void* handle, const float* images, size_t image_elements,
                       const int32_t* tokens, const uint8_t* token_mask,
                       size_t token_count, const float* noise, size_t noise_elements,
                       float* output, size_t output_elements);
int pi05_model_destroy(void* handle);
const char* pi05_model_last_error(void);
// Compile-time prefix geometry of this model and its required native stages.
int pi05_model_prefix_tokens(void);
// 32 for explicit bounded 544-token profiles; 200 for generic 712/968.
int pi05_model_max_valid_text_tokens(void);
// Exact CUDA image conversion values for each possible RGB uint8 channel.
int pi05_model_image_lut(void* handle, float* output, size_t elements);
int pi05_model_sample_noise(void* handle, float* output, size_t elements);

// Explicit optional backends from a verified execution bundle. Configure on
// the creating thread before first forward; changing precision requires its
// own task-quality validation. Paths are validated by the bundle loader.
int pi05_model_configure_vision_trt(void* handle, const char* helper,
                                  const char* engine);
int pi05_model_configure_prefix_trt(void* handle, const char* helper,
                                  const char* engine_dir, uint32_t layer_mask);

// Test-only diagnostics. Switches must be set on a fresh model before its
// first forward. Counter queries are read-only and do not alter cache state.
int pi05_model_diagnostic_capture_failure(void* handle, int mode);
int pi05_model_diagnostic_mask_layout_cache(void* handle, int enabled);
int pi05_model_diagnostic_layout_counts(void* handle, uint64_t* output, size_t elements);
int pi05_model_diagnostic_prefix_graph(void* handle, int enabled);
int pi05_model_diagnostic_invariant_cache(void* handle, int enabled);
int pi05_model_diagnostic_masked_image_cache(void* handle, int enabled);
int pi05_model_diagnostic_gpu_prefix_assembly(void* handle, int enabled);
// Fresh two-view (712/544-token) diagnostic only. Explicit paths, no implicit
// discovery, compilation, or fallback. Both artifacts change runtime identity.
int pi05_model_diagnostic_vision_trt(void* handle, const char* helper,
                                    const char* engine);
// layer_mask selects executed MLP layers 0..16; engine names layer_00.engine,
// etc. Pure BF16 engine outputs are added to the native BF16 residual.
int pi05_model_diagnostic_prefix_trt(void* handle, const char* helper,
                                    const char* engine_dir, uint32_t layer_mask);
// output[3] = {computed image views, cache hits, changed-third recomputes}.
int pi05_model_diagnostic_vision_counts(void* handle, uint64_t* output,
                                        size_t elements);
// Read-only post-forward capture of one executed prefix MLP layer. All arrays
// are BF16 bit patterns; prefix_tokens returns the compiled geometry.
int pi05_model_diagnostic_prefix_mlp(
    void* handle, size_t layer, uint16_t* mlp_input,
    size_t mlp_input_elements, uint16_t* down_input,
    size_t down_input_elements, uint16_t* mlp_output,
    size_t mlp_output_elements, size_t* prefix_tokens);
// Post-forward diagnostic only: all retained prefix tensors, including masked
// rows, must be finite. output[2] = {checked tensors, checked elements}.
// This synchronizing check is never part of normal inference or timing.
int pi05_model_diagnostic_prefix_finite(void* handle, uint64_t* output,
                                       size_t elements);
// Read-only post-forward expert attention capture from the final NFE
// step. All tensors except mask are host BF16 bit patterns, token-major.
// Counts: q/context=10*2048, suffix k/v=10*256, prefix k/v=prefix_tokens*256,
// mask=10*(prefix_tokens+10). Synchronizes; never used in normal inference.
int pi05_model_diagnostic_expert_attention(
    void* handle, size_t layer, void* rotated_q, size_t q_elements,
    void* suffix_k, size_t k_elements, void* suffix_v, size_t v_elements,
    void* prefix_k, size_t pk_elements, void* prefix_v, size_t pv_elements,
    float* mask, size_t mask_elements, void* context, size_t context_elements);
// Read-only post-forward capture of the actual final-NFE AdaRMS boundary.
// index 0..35 selects each layer's input/post norm and 36 the final norm.
// input/output are BF16[1,10,1024], gate is BF16[1024]. Synchronizes and
// never recomputes a normalization or mutates the captured graph.
int pi05_model_diagnostic_expert_adarms(
    void* handle, size_t index, void* input, size_t input_elements,
    void* output, size_t output_elements, void* gate, size_t gate_elements);
// Read-only post-forward SnapFlow N1 boundary capture. All arrays are host
// FP32. Counts are current/target/combined=1024, modulations=37*3072, and
// preclamp_velocity=10*32. This synchronizes and never mutates model caches.
int pi05_model_diagnostic_snapflow(
    void* handle, float* current_condition, size_t current_elements,
    float* target_condition, size_t target_elements,
    float* combined_condition, size_t combined_elements,
    float* modulations, size_t modulation_elements,
    float* preclamp_velocity, size_t velocity_elements);
#ifdef __cplusplus
}
#endif

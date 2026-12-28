#ifndef DM05_FASTINFER_RUNTIME_H_
#define DM05_FASTINFER_RUNTIME_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DM05_RUNTIME_ABI_VERSION 11u

#define DM05_PREFIX_MLP_FP8_TENSORRT 0u
#define DM05_PREFIX_MLP_BF16 1u

#define DM05_SAMPLING_LEGACY_EULER 0u
#define DM05_SAMPLING_SNAPFLOW1 1u
/* Selected by Rust only after verifying a public model_package student. */
#define DM05_SAMPLING_PUBLIC_SNAPFLOW1_FP32 2u

typedef struct Dm05Runtime Dm05Runtime;

typedef struct {
    uint32_t abi_version;
    int32_t cuda_device;
    const char* weight_pack_path;
    const char* vision_engine_path;
    const char* const* prefix_mlp_engine_paths;
    size_t prefix_mlp_engine_count;
    const size_t* prefix_buckets;
    size_t prefix_bucket_count;
    size_t diffusion_steps;
    uint32_t sampling_mode;
    float snapflow_velocity_clip;
    uint32_t prefix_mlp_backend;
    size_t image_count;
    size_t chunk_size;
    uint32_t thor_fp8;
    const char* thor_fp8_weight_pack_path;
} Dm05RuntimeConfig;

typedef struct {
    /* Contiguous NCHW image values encoded as IEEE 754 binary16 bits. */
    const uint16_t* images;
    size_t images_len;
    const int64_t* input_ids;
    size_t prefix_len;
    const int64_t* attention_mask;
    const int64_t* token_type_ids;
    const float* diffusion_noise;
    size_t diffusion_noise_len;
    const float* action_mask;
    size_t action_mask_len;
} Dm05InferRequest;

typedef struct {
    float* actions;
    size_t actions_capacity;
    size_t actions_len;
    size_t prefix_bucket;
    size_t cuda_graph_nodes;
    size_t suffix_iterations;
    size_t suffix_layer_executions;
    uint64_t policy_call_index;
    uint64_t cumulative_suffix_iterations;
    double model_latency_ms;
    double host_prepare_latency_ms;
    double input_upload_gpu_ms;
    double vision_gpu_ms;
    double graph_gpu_ms;
    double output_copy_gpu_ms;
} Dm05InferResponse;

uint32_t dm05_runtime_abi_version(void);
const char* dm05_runtime_tensorrt_version(void);
int dm05_runtime_cuda_version(void);

int dm05_runtime_create(const Dm05RuntimeConfig* config, Dm05Runtime** runtime, char* error,
                        size_t error_capacity);

int dm05_runtime_infer(Dm05Runtime* runtime, const Dm05InferRequest* request,
                       Dm05InferResponse* response, char* error, size_t error_capacity);

const char* dm05_runtime_device_name(const Dm05Runtime* runtime);
const char* dm05_runtime_device_uuid(const Dm05Runtime* runtime);

void dm05_runtime_destroy(Dm05Runtime* runtime);

#ifdef __cplusplus
}
#endif

#endif // DM05_FASTINFER_RUNTIME_H_

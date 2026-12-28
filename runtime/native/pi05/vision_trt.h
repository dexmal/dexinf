#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    PI05_VISION_TRT_BATCH = 2,
    PI05_VISION_TRT_INPUT_ELEMENTS = 2 * 3 * 224 * 224,
    PI05_VISION_TRT_OUTPUT_ELEMENTS = 2 * 256 * 2048,
};

typedef struct {
    uint32_t abi_version;
    int32_t compiled_trt_major;
    int32_t compiled_trt_minor;
    int32_t compiled_trt_patch;
    int32_t runtime_trt_version;
    size_t device_memory_bytes;
    size_t input_elements;
    size_t output_elements;
    char input_name[128];
    char output_name[128];
} Pi05VisionTrtInfo;

typedef struct {
    uint32_t abi_version;
    int32_t compiled_trt_major;
    int32_t compiled_trt_minor;
    int32_t compiled_trt_patch;
    int32_t runtime_trt_version;
    size_t device_memory_bytes;
    size_t rows;
    size_t input_elements;
    size_t output_elements;
    char input_name[128];
    char output_name[128];
} Pi05PrefixTrtInfo;

// The engine is fixed-batch FP16: input [2,3,224,224], output [2,256,2048].
int pi05_vision_trt_create(const char* engine_path, int device, void** handle);
// Input and output are caller-owned device FP16 buffers. Work is ordered on
// cuda_stream and remains asynchronous; NULL selects CUDA's valid default
// stream. Buffers must live until that stream has passed the enqueue. Switching
// streams first synchronizes the old stream.
int pi05_vision_trt_enqueue(void* handle, const uint16_t* input, size_t input_elements,
                            uint16_t* output, size_t output_elements, void* cuda_stream);
int pi05_vision_trt_info(void* handle, Pi05VisionTrtInfo* output, size_t output_bytes);
// Destroy synchronizes the last supplied stream before releasing TRT state.
// The caller must keep that stream alive through this call.
int pi05_vision_trt_destroy(void* handle);
// Passing NULL returns the calling thread's last create/argument error.
const char* pi05_vision_trt_last_error(void* handle);

// A Prefix engine is fixed BF16 [1,rows,2048] -> [1,rows,2048], where rows
// is exactly 544, 712 or 968. The result is the pure MLP output; residual addition
// remains in the native caller.
int pi05_prefix_trt_create(const char* engine_path, int device, size_t rows, void** handle);
int pi05_prefix_trt_enqueue(void* handle, const uint16_t* input, size_t input_elements,
                            uint16_t* output, size_t output_elements, void* cuda_stream);
int pi05_prefix_trt_info(void* handle, Pi05PrefixTrtInfo* output, size_t output_bytes);
int pi05_prefix_trt_destroy(void* handle);
const char* pi05_prefix_trt_last_error(void* handle);

#ifdef __cplusplus
}
#endif

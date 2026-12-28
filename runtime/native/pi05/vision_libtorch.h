#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All calls for a handle, including destruction, belong to its creating thread.
// Inputs are prepared FP32 NCHW [1,3,224,224]; outputs are BF16 [1,256,2048].
// This ABI intentionally matches the existing candidate's host handoff.
// Creation disables process-global cuBLAS/cuDNN TF32, matching the current
// single-model serving contract. Last-error text is thread-local and truncated
// at 4095 bytes. An error return never transfers ownership of a new handle.
int pi05_vision_create(const char* artifact, int device, void** handle);
int pi05_vision_forward(void* handle, const float* image, size_t image_elements, uint16_t* output,
                        size_t output_elements);
int pi05_vision_destroy(void* handle);
const char* pi05_vision_last_error(void);

#ifdef __cplusplus
}
#endif

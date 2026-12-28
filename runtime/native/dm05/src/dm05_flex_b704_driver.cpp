#include "dm05_flex_b704_driver.h"

#include "dm05_flex_b704_embedded.h"

#include <cstdio>
#include <mutex>

namespace {

struct LoadedKernel {
    CUmodule module = nullptr;
    CUfunction function = nullptr;
};

std::mutex kernel_mutex;
LoadedKernel kernels[2];

void SetError(CUresult result, const char* operation, char* output, std::size_t capacity) {
    if (output == nullptr || capacity == 0U) {
        return;
    }
    const char* name = nullptr;
    const char* description = nullptr;
    static_cast<void>(cuGetErrorName(result, &name));
    static_cast<void>(cuGetErrorString(result, &description));
    std::snprintf(output, capacity, "%s failed: %s (%s)", operation,
                  name == nullptr ? "unknown" : name,
                  description == nullptr ? "no description" : description);
}

CUresult LoadKernel(int full_attention, LoadedKernel** output, char* error,
                    std::size_t error_capacity) {
    if ((full_attention != 0 && full_attention != 1) || output == nullptr) {
        SetError(CUDA_ERROR_INVALID_VALUE, "LoadKernel arguments", error, error_capacity);
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::lock_guard<std::mutex> lock(kernel_mutex);
    LoadedKernel& loaded = kernels[full_attention];
    if (loaded.function != nullptr) {
        *output = &loaded;
        return CUDA_SUCCESS;
    }
    const void* cubin = full_attention != 0
                            ? static_cast<const void*>(dm05_flex_b704_full_cubin)
                            : static_cast<const void*>(dm05_flex_b704_sliding_cubin);
    CUresult result = cuModuleLoadData(&loaded.module, cubin);
    if (result != CUDA_SUCCESS) {
        SetError(result, "cuModuleLoadData", error, error_capacity);
        return result;
    }
    result =
        cuModuleGetFunction(&loaded.function, loaded.module, "triton_tem_fused_flex_attention_0");
    if (result != CUDA_SUCCESS) {
        SetError(result, "cuModuleGetFunction", error, error_capacity);
        static_cast<void>(cuModuleUnload(loaded.module));
        return result;
    }
    *output = &loaded;
    return CUDA_SUCCESS;
}

} // namespace

extern "C" CUresult dm05_load_flex_b704_exact(int full_attention, char* error_message,
                                              std::size_t error_message_capacity) {
    LoadedKernel* kernel = nullptr;
    return LoadKernel(full_attention, &kernel, error_message, error_message_capacity);
}

extern "C" CUresult dm05_unload_flex_b704_exact(char* error_message,
                                                std::size_t error_message_capacity) {
    if (error_message != nullptr && error_message_capacity != 0U) {
        error_message[0] = '\0';
    }
    std::lock_guard<std::mutex> lock(kernel_mutex);
    CUresult first_error = CUDA_SUCCESS;
    for (auto& loaded : kernels) {
        if (loaded.module == nullptr) {
            continue;
        }
        const CUresult result = cuModuleUnload(loaded.module);
        loaded = {};
        if (result != CUDA_SUCCESS && first_error == CUDA_SUCCESS) {
            first_error = result;
        }
    }
    if (first_error != CUDA_SUCCESS) {
        SetError(first_error, "cuModuleUnload", error_message, error_message_capacity);
    }
    return first_error;
}

extern "C" CUresult dm05_launch_flex_b704_exact(
    int full_attention, CUstream stream, CUdeviceptr query_bf16, CUdeviceptr key_bf16,
    CUdeviceptr value_bf16, CUdeviceptr lse_f32, CUdeviceptr unused_max_f32,
    CUdeviceptr partial_count_i32, CUdeviceptr partial_index_i32, CUdeviceptr full_count_i32,
    CUdeviceptr full_index_i32, CUdeviceptr cache_position_i64, CUdeviceptr token_type_i64,
    CUdeviceptr image_group_i64, CUdeviceptr attention_bool, CUdeviceptr output_bf16,
    char* error_message, std::size_t error_message_capacity) {
    if (error_message != nullptr && error_message_capacity != 0U) {
        error_message[0] = '\0';
    }
    LoadedKernel* kernel = nullptr;
    CUresult result = LoadKernel(full_attention, &kernel, error_message, error_message_capacity);
    if (result != CUDA_SUCCESS) {
        return result;
    }
    CUdeviceptr global_scratch = 0;
    CUdeviceptr profile_scratch = 0;
    void* parameters[] = {
        &query_bf16,     &key_bf16,           &value_bf16,        &lse_f32,
        &unused_max_f32, &partial_count_i32,  &partial_index_i32, &full_count_i32,
        &full_index_i32, &cache_position_i64, &token_type_i64,    &image_group_i64,
        &attention_bool, &output_bf16,        &global_scratch,    &profile_scratch,
    };
    result =
        cuLaunchKernel(kernel->function, 44, 1, 8, 128, 1, 1, 25600, stream, parameters, nullptr);
    if (result != CUDA_SUCCESS) {
        SetError(result, "cuLaunchKernel", error_message, error_message_capacity);
    }
    return result;
}

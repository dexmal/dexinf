#ifndef DM05_FLEX_B704_DRIVER_H_
#define DM05_FLEX_B704_DRIVER_H_

#include <cuda.h>

#include <cstddef>

extern "C" CUresult dm05_load_flex_b704_exact(int full_attention, char* error_message,
                                              std::size_t error_message_capacity);

extern "C" CUresult dm05_unload_flex_b704_exact(char* error_message,
                                                std::size_t error_message_capacity);

extern "C" CUresult dm05_launch_flex_b704_exact(
    int full_attention, CUstream stream, CUdeviceptr query_bf16, CUdeviceptr key_bf16,
    CUdeviceptr value_bf16, CUdeviceptr lse_f32, CUdeviceptr unused_max_f32,
    CUdeviceptr partial_count_i32, CUdeviceptr partial_index_i32, CUdeviceptr full_count_i32,
    CUdeviceptr full_index_i32, CUdeviceptr cache_position_i64, CUdeviceptr token_type_i64,
    CUdeviceptr image_group_i64, CUdeviceptr attention_bool, CUdeviceptr output_bf16,
    char* error_message, std::size_t error_message_capacity);

#endif // DM05_FLEX_B704_DRIVER_H_

#include "dm05_public_transpose.h"
#include <cuda_runtime.h>

namespace dm05 {
namespace {
__global__ void TransposeOutputWeight(const std::uint16_t* input, std::uint16_t* output,
                                      std::size_t input_features, std::size_t output_features) {
    __shared__ std::uint16_t tile[32][33];
    const unsigned column = blockIdx.x * 32 + threadIdx.x;
    const unsigned row = blockIdx.y * 32 + threadIdx.y;
    for (unsigned offset = 0; offset < 32; offset += 8) {
        tile[threadIdx.y + offset][threadIdx.x] = input[(row + offset) * output_features + column];
    }
    __syncthreads();
    const unsigned output_column = blockIdx.y * 32 + threadIdx.x;
    const unsigned output_row = blockIdx.x * 32 + threadIdx.y;
    for (unsigned offset = 0; offset < 32; offset += 8) {
        output[(output_row + offset) * input_features + output_column] =
            tile[threadIdx.x][threadIdx.y + offset];
    }
}
} // namespace

cudaError_t TransposePublicOutputWeight(cudaStream_t stream, const std::uint16_t* packed,
                                        std::uint16_t* original) {
    return TransposePublicLinearWeight(stream, packed, original, 2048, 2560);
}

cudaError_t TransposePublicLinearWeight(cudaStream_t stream, const std::uint16_t* packed,
                                        std::uint16_t* original, std::size_t input_features,
                                        std::size_t output_features) {
    const bool supported =
        (input_features == 2048 && (output_features == 2560 || output_features == 1024)) ||
        (input_features == 2560 && output_features == 10240) ||
        (input_features == 10240 && output_features == 2560) ||
        (input_features == 1024 && output_features == 4096) ||
        (input_features == 4096 && output_features == 1024);
    if (!supported || packed == nullptr || original == nullptr || packed == original) {
        return cudaErrorInvalidValue;
    }
    TransposeOutputWeight<<<dim3(output_features / 32, input_features / 32), dim3(32, 8), 0,
                            stream>>>(packed, original, input_features, output_features);
    return cudaGetLastError();
}
} // namespace dm05

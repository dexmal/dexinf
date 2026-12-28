#include "dm05_device_weights.h"
#include "dm05_weight_pack.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cerr << "usage: " << argv[0] << " WEIGHT_PACK\n";
            return 2;
        }
        std::string error;
        auto host = dm05::WeightPack::Open(argv[1], &error);
        if (host == nullptr) {
            throw std::runtime_error(error);
        }
        cudaStream_t stream = nullptr;
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        auto device = dm05::DeviceWeightPack::Upload(*host, stream, &error);
        if (device == nullptr) {
            throw std::runtime_error(error);
        }

        constexpr std::string_view kTensorName = "language.layers.0.attn.qkv.weight";
        const auto* host_tensor = host->Find(kTensorName);
        const auto* device_tensor = device->Find(kTensorName);
        if (host_tensor == nullptr || device_tensor == nullptr) {
            throw std::runtime_error("representative QKV tensor is missing");
        }
        if (host_tensor->shape.size() != 2 || host_tensor->shape[0] != 2560 ||
            host_tensor->shape[1] != 4096 || host_tensor->bytes != device_tensor->bytes ||
            host_tensor->file_offset != device_tensor->slab_offset) {
            throw std::runtime_error("representative QKV metadata mismatch");
        }

        constexpr std::size_t kSampleBytes = 4096;
        std::vector<std::byte> actual(kSampleBytes);
        CheckCuda(cudaMemcpyAsync(actual.data(), device_tensor->data, actual.size(),
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync device-to-host");
        CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        if (std::memcmp(actual.data(), host_tensor->data, actual.size()) != 0) {
            throw std::runtime_error("uploaded QKV bytes differ from the host pack");
        }
        std::cout << "device weight slab smoke passed: tensors=" << device->tensors().size()
                  << ", bytes=" << device->allocation_bytes()
                  << ", qkv_offset=" << device_tensor->slab_offset << '\n';
        device.reset();
        CheckCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

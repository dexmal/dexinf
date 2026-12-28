#include "dm05_tensorrt.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

bool CudaOk(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }
    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

std::vector<std::byte> ReadFile(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return {};
    }
    const auto size = stream.tellg();
    if (size <= 0) {
        return {};
    }
    stream.seekg(0);
    std::vector<std::byte> value(static_cast<std::size_t>(size));
    stream.read(reinterpret_cast<char*>(value.data()), size);
    return value;
}

std::size_t Elements(const std::vector<std::int64_t>& shape) {
    std::size_t value = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0 || static_cast<std::uint64_t>(dimension) >
                                  std::numeric_limits<std::size_t>::max() / value) {
            return 0;
        }
        value *= static_cast<std::size_t>(dimension);
    }
    return value;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: tensorrt_execute_smoke ENGINE INPUT EXPECTED DIM...\n";
        return 2;
    }
    std::vector<std::int64_t> input_shape;
    for (int index = 4; index < argc; ++index) {
        input_shape.push_back(std::stoll(argv[index]));
    }
    std::string error;
    auto engine = dm05::TensorRtEngine::Open(argv[1], &error);
    if (engine == nullptr) {
        std::cerr << error << '\n';
        return 1;
    }
    const dm05::TensorRtTensor* input = nullptr;
    const dm05::TensorRtTensor* output = nullptr;
    for (const auto& tensor : engine->tensors()) {
        if (tensor.mode == nvinfer1::TensorIOMode::kINPUT) {
            input = &tensor;
        } else if (tensor.mode == nvinfer1::TensorIOMode::kOUTPUT) {
            output = &tensor;
        }
    }
    if (input == nullptr || output == nullptr || input->dtype != nvinfer1::DataType::kHALF ||
        output->dtype != nvinfer1::DataType::kHALF ||
        !engine->SetInputShape(input->name, input_shape, &error)) {
        std::cerr << "unsupported TensorRT smoke contract: " << error << '\n';
        return 1;
    }
    const auto output_shape = engine->TensorShape(output->name);
    const std::size_t input_bytes = Elements(input_shape) * 2;
    const std::size_t output_bytes = Elements(output_shape) * 2;
    const auto host_input = ReadFile(argv[2]);
    const auto expected = ReadFile(argv[3]);
    if (host_input.size() != input_bytes || expected.size() != output_bytes) {
        std::cerr << "golden byte size does not match TensorRT shapes\n";
        return 1;
    }

    void* device_input = nullptr;
    void* device_output = nullptr;
    void* device_memory = nullptr;
    cudaStream_t stream = nullptr;
    if (!CudaOk(cudaStreamCreate(&stream), "cudaStreamCreate") ||
        !CudaOk(cudaMalloc(&device_input, input_bytes), "cudaMalloc input") ||
        !CudaOk(cudaMalloc(&device_output, output_bytes), "cudaMalloc output") ||
        (engine->device_memory_bytes() > 0 &&
         !CudaOk(cudaMalloc(&device_memory, engine->device_memory_bytes()),
                 "cudaMalloc TensorRT device memory")) ||
        !engine->SetDeviceMemory(device_memory, engine->device_memory_bytes(), &error) ||
        !engine->SetTensorAddress(input->name, device_input, &error) ||
        !engine->SetTensorAddress(output->name, device_output, &error) ||
        !CudaOk(cudaMemcpyAsync(device_input, host_input.data(), input_bytes,
                                cudaMemcpyHostToDevice, stream),
                "copy input") ||
        !engine->Enqueue(stream, &error)) {
        std::cerr << "TensorRT setup or enqueue failed: " << error << '\n';
        return 1;
    }
    std::vector<std::byte> actual(output_bytes);
    if (!CudaOk(cudaMemcpyAsync(actual.data(), device_output, output_bytes, cudaMemcpyDeviceToHost,
                                stream),
                "copy output") ||
        !CudaOk(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) {
        return 1;
    }
    const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
    if (mismatch.first != actual.end()) {
        const auto byte_index = static_cast<std::size_t>(mismatch.first - actual.begin());
        std::cerr << "TensorRT output differs at byte " << byte_index
                  << ": native=" << std::to_integer<int>(*mismatch.first)
                  << ", Python=" << std::to_integer<int>(*mismatch.second) << '\n';
        return 1;
    }
    std::cout << "TensorRT native execution parity passed: engine=" << argv[1]
              << ", input=" << input->name << ", output=" << output->name
              << ", output_bytes=" << output_bytes << '\n';

    cudaFree(device_memory);
    cudaFree(device_output);
    cudaFree(device_input);
    cudaStreamDestroy(stream);
    return 0;
}

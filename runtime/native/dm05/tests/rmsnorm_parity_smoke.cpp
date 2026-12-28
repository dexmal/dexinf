#include "dm05_weight_pack.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
#include "dm05_prefix_input_rmsnorm_b704_linked.h"
}

namespace {

constexpr std::size_t kRows = 704;
constexpr std::size_t kHidden = 2560;
constexpr std::size_t kElements = kRows * kHidden;

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void CheckDriver(CUresult status, std::string_view operation) {
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* name = nullptr;
    const char* message = nullptr;
    static_cast<void>(cuGetErrorName(status, &name));
    static_cast<void>(cuGetErrorString(status, &message));
    throw std::runtime_error(std::string(operation) + ": " + (name == nullptr ? "unknown" : name) +
                             " (" + (message == nullptr ? "no message" : message) + ")");
}

std::vector<std::uint16_t> ReadBf16(const std::string& path, std::size_t elements) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream || static_cast<std::size_t>(stream.tellg()) != elements * sizeof(std::uint16_t)) {
        throw std::runtime_error("invalid BF16 tensor: " + path);
    }
    stream.seekg(0);
    std::vector<std::uint16_t> output(elements);
    stream.read(reinterpret_cast<char*>(output.data()),
                static_cast<std::streamsize>(output.size() * sizeof(output.front())));
    if (!stream) {
        throw std::runtime_error("cannot read BF16 tensor: " + path);
    }
    return output;
}

class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCuda(cudaMalloc(&pointer_, bytes), "cudaMalloc");
    }
    ~DeviceBuffer() {
        static_cast<void>(cudaFree(pointer_));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* get() const {
        return pointer_;
    }
    CUdeviceptr driver() const {
        return reinterpret_cast<CUdeviceptr>(pointer_);
    }

  private:
    void* pointer_ = nullptr;
};

float Bf16ToFloat(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "usage: " << argv[0] << " WEIGHT_PACK INPUT_BF16 EXPECTED_BF16\n";
            return 2;
        }
        std::string error;
        auto pack = dm05::WeightPack::Open(argv[1], &error);
        if (pack == nullptr) {
            throw std::runtime_error(error);
        }
        const auto* weight = pack->Find("language.layers.0.input_norm.weight");
        if (weight == nullptr || weight->dtype != dm05::PackedDtype::kBf16 ||
            weight->shape.size() != 1 || weight->shape[0] != kHidden ||
            weight->bytes != kHidden * sizeof(std::uint16_t)) {
            throw std::runtime_error("invalid layer-0 input RMSNorm weight");
        }
        const auto input = ReadBf16(argv[2], kElements);
        const auto expected = ReadBf16(argv[3], kElements);

        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        cudaStream_t stream = nullptr;
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        DeviceBuffer device_input(input.size() * sizeof(input.front()));
        DeviceBuffer device_weight(weight->bytes);
        DeviceBuffer device_output(expected.size() * sizeof(expected.front()));
        CheckCuda(cudaMemcpyAsync(device_input.get(), input.data(),
                                  input.size() * sizeof(input.front()), cudaMemcpyHostToDevice,
                                  stream),
                  "upload RMSNorm input");
        CheckCuda(cudaMemcpyAsync(device_weight.get(), weight->data, weight->bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "upload RMSNorm weight");

        load_dm05_prefix_input_rmsnorm_b704();
        bool found_exact = false;
        const int algorithms = dm05_prefix_input_rmsnorm_b704_get_num_algos();
        std::vector<std::uint16_t> actual(kElements);
        for (int algorithm = 0; algorithm < algorithms; ++algorithm) {
            CheckDriver(dm05_prefix_input_rmsnorm_b704(
                            reinterpret_cast<CUstream>(stream), device_input.driver(),
                            device_weight.driver(), device_output.driver(), algorithm),
                        "launch Prefix RMSNorm algorithm");
            CheckCuda(cudaMemcpyAsync(actual.data(), device_output.get(),
                                      actual.size() * sizeof(actual.front()),
                                      cudaMemcpyDeviceToHost, stream),
                      "download Prefix RMSNorm output");
            CheckCuda(cudaStreamSynchronize(stream), "synchronize Prefix RMSNorm");
            std::size_t mismatches = 0;
            float maximum = 0.0F;
            double total = 0.0;
            for (std::size_t index = 0; index < actual.size(); ++index) {
                mismatches += static_cast<std::size_t>(actual[index] != expected[index]);
                const float difference =
                    std::abs(Bf16ToFloat(actual[index]) - Bf16ToFloat(expected[index]));
                maximum = std::max(maximum, difference);
                total += difference;
            }
            std::cout << "RMSNorm algo " << algorithm << ": max=" << maximum
                      << ", mean=" << total / actual.size() << ", mismatches=" << mismatches << '/'
                      << actual.size() << '\n';
            found_exact = found_exact || mismatches == 0;
        }
        unload_dm05_prefix_input_rmsnorm_b704();
        CheckCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        return found_exact ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

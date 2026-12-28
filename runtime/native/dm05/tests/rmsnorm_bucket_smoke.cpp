#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
#include "dm05_prefix_input_rmsnorm_b576_linked.h"
#include "dm05_prefix_input_rmsnorm_b704_linked.h"
#include "dm05_prefix_input_rmsnorm_b768_linked.h"
#include "dm05_prefix_input_rmsnorm_b896_linked.h"
#include "dm05_prefix_input_rmsnorm_b1024_linked.h"
}

namespace {

constexpr std::size_t kHidden = 2560;
constexpr std::size_t kCanaryBytes = 64;

using Kernel = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr);
using Count = int (*)(void);
using Lifetime = void (*)(void);

struct Bucket {
    std::size_t rows;
    Kernel kernel;
    Count count;
    Lifetime load;
    Lifetime unload;
};

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void CheckDriver(CUresult status, std::string_view operation) {
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* message = nullptr;
    static_cast<void>(cuGetErrorString(status, &message));
    throw std::runtime_error(std::string(operation) + ": " +
                             (message == nullptr ? "unknown CUDA driver error" : message));
}

std::uint16_t FloatToBf16(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

float Bf16ToFloat(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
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

} // namespace

int main() {
    try {
        const std::vector<Bucket> buckets = {
            {576, dm05_prefix_input_rmsnorm_b576_default,
             dm05_prefix_input_rmsnorm_b576_get_num_algos, load_dm05_prefix_input_rmsnorm_b576,
             unload_dm05_prefix_input_rmsnorm_b576},
            {704, dm05_prefix_input_rmsnorm_b704_default,
             dm05_prefix_input_rmsnorm_b704_get_num_algos, load_dm05_prefix_input_rmsnorm_b704,
             unload_dm05_prefix_input_rmsnorm_b704},
            {768, dm05_prefix_input_rmsnorm_b768_default,
             dm05_prefix_input_rmsnorm_b768_get_num_algos, load_dm05_prefix_input_rmsnorm_b768,
             unload_dm05_prefix_input_rmsnorm_b768},
            {896, dm05_prefix_input_rmsnorm_b896_default,
             dm05_prefix_input_rmsnorm_b896_get_num_algos, load_dm05_prefix_input_rmsnorm_b896,
             unload_dm05_prefix_input_rmsnorm_b896},
            {1024, dm05_prefix_input_rmsnorm_b1024_default,
             dm05_prefix_input_rmsnorm_b1024_get_num_algos, load_dm05_prefix_input_rmsnorm_b1024,
             unload_dm05_prefix_input_rmsnorm_b1024},
        };
        const std::size_t maximum_elements = buckets.back().rows * kHidden;
        std::vector<std::uint16_t> input(maximum_elements);
        std::vector<std::uint16_t> weight(kHidden);
        for (std::size_t index = 0; index < input.size(); ++index) {
            const int numerator = static_cast<int>((index * 17U + 3U) % 127U) - 63;
            input[index] = FloatToBf16(static_cast<float>(numerator) / 32.0F);
        }
        for (std::size_t index = 0; index < weight.size(); ++index) {
            const int numerator = static_cast<int>((index * 13U + 5U) % 31U) - 15;
            weight[index] = FloatToBf16(static_cast<float>(numerator) / 128.0F);
        }

        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        cudaStream_t stream = nullptr;
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        DeviceBuffer device_input(input.size() * sizeof(input.front()));
        DeviceBuffer device_weight(weight.size() * sizeof(weight.front()));
        DeviceBuffer device_output(input.size() * sizeof(input.front()) + kCanaryBytes);
        CheckCuda(cudaMemcpyAsync(device_input.get(), input.data(),
                                  input.size() * sizeof(input.front()), cudaMemcpyHostToDevice,
                                  stream),
                  "upload input");
        CheckCuda(cudaMemcpyAsync(device_weight.get(), weight.data(),
                                  weight.size() * sizeof(weight.front()), cudaMemcpyHostToDevice,
                                  stream),
                  "upload weight");

        for (const Bucket& bucket : buckets) {
            if (bucket.count() != 1) {
                throw std::runtime_error("unexpected RMSNorm algorithm count");
            }
            const std::size_t elements = bucket.rows * kHidden;
            const std::size_t bytes = elements * sizeof(std::uint16_t);
            std::vector<std::uint16_t> first(elements);
            std::vector<std::uint16_t> second(elements);
            std::vector<std::uint8_t> canary(kCanaryBytes);
            bucket.load();
            CheckCuda(cudaMemsetAsync(device_output.get(), 0xa5, bytes + kCanaryBytes, stream),
                      "initialize output and canary");
            CheckDriver(bucket.kernel(reinterpret_cast<CUstream>(stream), device_input.driver(),
                                      device_weight.driver(), device_output.driver()),
                        "launch prefix RMSNorm");
            CheckCuda(cudaMemcpyAsync(first.data(), device_output.get(), bytes,
                                      cudaMemcpyDeviceToHost, stream),
                      "download first output");
            CheckCuda(cudaMemcpyAsync(canary.data(),
                                      static_cast<std::uint8_t*>(device_output.get()) + bytes,
                                      kCanaryBytes, cudaMemcpyDeviceToHost, stream),
                      "download canary");
            CheckDriver(bucket.kernel(reinterpret_cast<CUstream>(stream), device_input.driver(),
                                      device_weight.driver(), device_output.driver()),
                        "repeat prefix RMSNorm");
            CheckCuda(cudaMemcpyAsync(second.data(), device_output.get(), bytes,
                                      cudaMemcpyDeviceToHost, stream),
                      "download second output");
            CheckCuda(cudaStreamSynchronize(stream), "synchronize prefix RMSNorm");
            bucket.unload();

            if (first != second) {
                throw std::runtime_error("non-deterministic RMSNorm output for b" +
                                         std::to_string(bucket.rows));
            }
            if (!std::all_of(canary.begin(), canary.end(),
                             [](std::uint8_t value) { return value == 0xa5U; })) {
                throw std::runtime_error("RMSNorm wrote past b" + std::to_string(bucket.rows));
            }
            if (!std::all_of(first.begin(), first.end(), [](std::uint16_t value) {
                    return std::isfinite(Bf16ToFloat(value));
                })) {
                throw std::runtime_error("non-finite RMSNorm output for b" +
                                         std::to_string(bucket.rows));
            }
            std::cout << "RMSNorm b" << bucket.rows << ": launch/determinism/canary OK\n";
        }
        CheckCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

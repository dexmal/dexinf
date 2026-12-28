#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace dm05 {
class DeviceBuffer {
  public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t bytes) {
        Allocate(bytes);
    }
    ~DeviceBuffer() {
        static_cast<void>(cudaFree(pointer_));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void Allocate(std::size_t bytes) {
        if (pointer_ || !bytes)
            throw std::logic_error("invalid DM05 device-buffer allocation");
        const auto status = cudaMalloc(&pointer_, bytes);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("cudaMalloc: ") + cudaGetErrorString(status));
        bytes_ = bytes;
    }
    void* get() const {
        return pointer_;
    }
    std::size_t bytes() const {
        return bytes_;
    }
    CUdeviceptr driver() const {
        return reinterpret_cast<CUdeviceptr>(pointer_);
    }

  private:
    void* pointer_ = nullptr;
    std::size_t bytes_ = 0;
};
} // namespace dm05

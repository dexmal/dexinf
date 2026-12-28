#ifndef DM05_FASTINFER_DEVICE_WEIGHTS_H_
#define DM05_FASTINFER_DEVICE_WEIGHTS_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dm05_weight_pack.h"

namespace dm05 {

struct DeviceTensorView {
    std::string_view name;
    PackedDtype dtype;
    std::span<const std::uint64_t> shape;
    void* data;
    std::size_t bytes;
    std::uint64_t slab_offset;
};

class DeviceWeightPack {
  public:
    static std::unique_ptr<DeviceWeightPack> Upload(const WeightPack& host, cudaStream_t stream,
                                                    std::string* error);

    ~DeviceWeightPack();
    DeviceWeightPack(const DeviceWeightPack&) = delete;
    DeviceWeightPack& operator=(const DeviceWeightPack&) = delete;

    const DeviceTensorView* Find(std::string_view name) const;
    std::span<const DeviceTensorView> tensors() const {
        return views_;
    }
    void* base() const {
        return allocation_;
    }
    std::size_t allocation_bytes() const {
        return allocation_bytes_;
    }

  private:
    DeviceWeightPack() = default;

    void* allocation_ = nullptr;
    std::size_t allocation_bytes_ = 0;
    std::vector<DeviceTensorView> views_;
};

} // namespace dm05

#endif // DM05_FASTINFER_DEVICE_WEIGHTS_H_

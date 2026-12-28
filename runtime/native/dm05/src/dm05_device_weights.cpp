#include "dm05_device_weights.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace dm05 {
namespace {

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

bool CudaOk(cudaError_t status, std::string_view operation, std::string* error) {
    if (status == cudaSuccess) {
        return true;
    }
    SetError(error, std::string(operation) + ": " + cudaGetErrorString(status));
    return false;
}

} // namespace

std::unique_ptr<DeviceWeightPack>
DeviceWeightPack::Upload(const WeightPack& host, cudaStream_t stream, std::string* error) {
    const auto tensors = host.tensors();
    if (tensors.empty()) {
        SetError(error, "cannot upload an empty weight pack");
        return nullptr;
    }
    std::uint64_t required_bytes = 0;
    for (const auto& tensor : tensors) {
        if (tensor.file_offset > std::numeric_limits<std::uint64_t>::max() - tensor.bytes) {
            SetError(error, "device weight-pack size overflow");
            return nullptr;
        }
        required_bytes =
            std::max(required_bytes, tensor.file_offset + static_cast<std::uint64_t>(tensor.bytes));
    }
    if (required_bytes == 0 || required_bytes > std::numeric_limits<std::size_t>::max()) {
        SetError(error, "device weight-pack allocation size is invalid");
        return nullptr;
    }

    auto device = std::unique_ptr<DeviceWeightPack>(new DeviceWeightPack());
    device->allocation_bytes_ = static_cast<std::size_t>(required_bytes);
    if (!CudaOk(cudaMalloc(&device->allocation_, device->allocation_bytes_),
                "cannot allocate device weight slab", error)) {
        return nullptr;
    }

    device->views_.reserve(tensors.size());
    auto* base = static_cast<std::byte*>(device->allocation_);
    for (const auto& tensor : tensors) {
        void* destination = base + tensor.file_offset;
        if (!CudaOk(cudaMemcpyAsync(destination, tensor.data, tensor.bytes, cudaMemcpyHostToDevice,
                                    stream),
                    "cannot upload tensor " + std::string(tensor.name), error)) {
            return nullptr;
        }
        device->views_.push_back(DeviceTensorView{
            .name = tensor.name,
            .dtype = tensor.dtype,
            .shape = tensor.shape,
            .data = destination,
            .bytes = tensor.bytes,
            .slab_offset = tensor.file_offset,
        });
    }
    if (!CudaOk(cudaStreamSynchronize(stream), "cannot synchronize device weight upload", error)) {
        return nullptr;
    }
    return device;
}

DeviceWeightPack::~DeviceWeightPack() {
    if (allocation_ != nullptr) {
        static_cast<void>(cudaFree(allocation_));
    }
}

const DeviceTensorView* DeviceWeightPack::Find(std::string_view name) const {
    const auto found =
        std::lower_bound(views_.begin(), views_.end(), name,
                         [](const DeviceTensorView& tensor, std::string_view candidate) {
                             return tensor.name < candidate;
                         });
    if (found == views_.end() || found->name != name) {
        return nullptr;
    }
    return &*found;
}

} // namespace dm05

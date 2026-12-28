#include "dexinf/cuda/context.h"

#include <utility>

namespace dexinf::cuda {
namespace {

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

std::string DriverError(CUresult result) {
    const char* name = nullptr;
    static_cast<void>(cuGetErrorName(result, &name));
    return name == nullptr ? "CUresult " + std::to_string(result) : name;
}

} // namespace

bool CurrentContext(CUcontext* context, std::string* error) {
    CUcontext current = nullptr;
    const CUresult result = cuCtxGetCurrent(&current);
    if (result != CUDA_SUCCESS) {
        SetError(error, "cannot read current CUDA context: " + DriverError(result));
        return false;
    }
    if (current == nullptr) {
        SetError(error, "no CUDA context is current on this thread");
        return false;
    }
    *context = current;
    return true;
}

bool ContextOwner::CheckCurrent(CUcontext* current, std::string* error) const {
    CUcontext context = nullptr;
    if (!CurrentContext(&context, error)) {
        return false;
    }
    if (context_ != nullptr && context != context_) {
        SetError(error, "resources are owned by another CUDA context; cross-context "
                        "sharing is not supported");
        return false;
    }
    if (current != nullptr) {
        *current = context;
    }
    return true;
}

CUcontext ContextOwner::Disown() noexcept {
    const CUcontext owner = context_;
    context_ = nullptr;
    return owner;
}

} // namespace dexinf::cuda

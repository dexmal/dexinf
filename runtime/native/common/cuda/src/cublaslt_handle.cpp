#include "dexinf/cuda/cublaslt_handle.h"
#include "dexinf/cuda/context.h"

#include <cublas_v2.h>

#include <string_view>
#include <utility>

namespace dexinf::cuda {
namespace {

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

bool CublasOk(cublasStatus_t status, std::string_view operation, std::string* error) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    SetError(error, std::string(operation) + ": " + cublasGetStatusString(status));
    return false;
}

bool ReadCurrentContext(CUcontext* context, std::string* error) {
    const CUresult status = cuCtxGetCurrent(context);
    if (status == CUDA_SUCCESS) {
        return true;
    }
    SetError(error, "cannot query cuBLASLt CUDA context: driver error " +
                        std::to_string(static_cast<int>(status)));
    return false;
}

} // namespace

std::unique_ptr<CublasLtHandle> CublasLtHandle::Create(std::size_t workspace_bytes,
                                                       std::string* error) {
    int device = -1;
    const cudaError_t device_status = cudaGetDevice(&device);
    if (device_status != cudaSuccess) {
        SetError(error, std::string("cannot query cuBLASLt owning device: ") +
                            cudaGetErrorString(device_status));
        return nullptr;
    }
    CUcontext context = nullptr;
    if (!ReadCurrentContext(&context, error)) {
        return nullptr;
    }
    if (context == nullptr) {
        // cudaGetDevice alone need not establish a current context. Initialize
        // the selected primary context only when no driver context is current;
        // cudaSetDevice would otherwise replace a caller's non-primary context.
        const cudaError_t status = cudaSetDevice(device);
        if (status != cudaSuccess) {
            SetError(error, std::string("cannot initialize cuBLASLt CUDA context: ") +
                                cudaGetErrorString(status));
            return nullptr;
        }
        if (!ReadCurrentContext(&context, error)) {
            return nullptr;
        }
        if (context == nullptr) {
            SetError(error, "no CUDA context is current after device initialization");
            return nullptr;
        }
    }
    auto owned = std::unique_ptr<CublasLtHandle>(new CublasLtHandle(device, context));
    if (!CublasOk(cublasLtCreate(&owned->handle_), "cannot create cuBLASLt handle", error)) {
        return nullptr;
    }
    owned->workspace_bytes_ = workspace_bytes;
    if (workspace_bytes > 0) {
        const cudaError_t status = cudaMalloc(&owned->workspace_, workspace_bytes);
        if (status != cudaSuccess) {
            SetError(error, std::string("cannot allocate cuBLASLt workspace: ") +
                                cudaGetErrorString(status));
            return nullptr;
        }
    }
    return owned;
}

CublasLtHandle::~CublasLtHandle() {
    const ScopedCurrentContext owner(context_);
    if (!owner.active()) {
        // A lost/destroyed context or a failed query must never cause cleanup in
        // a different context. The process owns recovery from this fatal state.
        return;
    }
    if (workspace_ != nullptr) {
        cudaFree(workspace_);
    }
    if (handle_ != nullptr) {
        cublasLtDestroy(handle_);
    }
}

bool CublasLtHandle::CheckCurrentDevice(std::string* error) const {
    int current = -1;
    const cudaError_t status = cudaGetDevice(&current);
    if (status != cudaSuccess) {
        SetError(error,
                 std::string("cannot query current CUDA device: ") + cudaGetErrorString(status));
        return false;
    }
    if (current != device_) {
        SetError(error, "cuBLASLt handle belongs to CUDA device " + std::to_string(device_) +
                            ", current device is " + std::to_string(current));
        return false;
    }
    CUcontext context = nullptr;
    if (!ReadCurrentContext(&context, error)) {
        return false;
    }
    if (context != context_) {
        SetError(error, "cuBLASLt resources belong to another CUDA context; "
                        "cross-context use is not supported");
        return false;
    }
    return true;
}

} // namespace dexinf::cuda

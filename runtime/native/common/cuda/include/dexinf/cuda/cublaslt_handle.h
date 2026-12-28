#ifndef DEXINF_CUDA_CUBLASLT_HANDLE_H_
#define DEXINF_CUDA_CUBLASLT_HANDLE_H_

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <string>

namespace dexinf::cuda {

// Owns one cuBLASLt handle and its optional device workspace.
//
// Context: Create binds to the calling thread's current CUDA context, which
// can be a driver-created context. If none is current, it initializes the
// selected device's primary context. The context must outlive this owner.
// The handle, workspace and plans may only be used in that exact context
// (CheckCurrentDevice checks both the device ordinal and context identity).
// Destruction enters the owning context and restores the caller's exact
// context. If entry fails, resources are intentionally leaked rather than
// touched from an unverified context; destruction never throws.
// Stream: none is bound; each matmul names its stream. The workspace is shared
// by all plans of this handle, so their calls and graph replays must be
// serialized on one stream.
// Lifetime: outlive every plan and every captured CUDA graph that references
// the handle or the workspace address. No numerics are chosen here.
class CublasLtHandle {
  public:
    static std::unique_ptr<CublasLtHandle> Create(std::size_t workspace_bytes, std::string* error);
    ~CublasLtHandle();
    CublasLtHandle(const CublasLtHandle&) = delete;
    CublasLtHandle& operator=(const CublasLtHandle&) = delete;

    cublasLtHandle_t handle() const {
        return handle_;
    }
    void* workspace() const {
        return workspace_;
    }
    std::size_t workspace_bytes() const {
        return workspace_bytes_;
    }
    int device() const {
        return device_;
    }
    // Fails unless the owning device AND context are current on this thread.
    // The method name is retained for existing callers.
    bool CheckCurrentDevice(std::string* error) const;

  private:
    CublasLtHandle(int device, CUcontext context) : device_(device), context_(context) {}
    int device_ = -1;
    CUcontext context_ = nullptr;
    cublasLtHandle_t handle_ = nullptr;
    void* workspace_ = nullptr;
    std::size_t workspace_bytes_ = 0;
};

} // namespace dexinf::cuda

#endif // DEXINF_CUDA_CUBLASLT_HANDLE_H_

#ifndef DEXINF_CUDA_CONTEXT_H_
#define DEXINF_CUDA_CONTEXT_H_

#include <cuda.h>

#include <string>

namespace dexinf::cuda {

// Reads the calling thread's current driver context. No current context is an
// error: process-global driver resources must never be created context-less.
bool CurrentContext(CUcontext* context, std::string* error);

// Records the single driver context that owns process-global driver resources
// such as generated CUmodule/CUfunction tables. Those handles are only valid in
// the context that loaded them, so a second user from another context (e.g. the
// primary context of another GPU) is rejected instead of sharing them.
//
// This is single-owner affinity, not per-context instances: one service
// instance per process remains the supported deployment. Not thread-safe;
// callers serialize it with the resources it guards.
class ContextOwner {
  public:
    // Stores the current context in *current (optional). Fails when no context
    // is current, or when an owner is recorded and is not the current context.
    bool CheckCurrent(CUcontext* current, std::string* error) const;
    void Own(CUcontext context) noexcept {
        context_ = context;
    }
    // Clears and returns the owner.
    CUcontext Disown() noexcept;
    bool owned() const {
        return context_ != nullptr;
    }
    CUcontext context() const {
        return context_;
    }

  private:
    CUcontext context_ = nullptr;
};

// Makes `context` current for this scope when it is not already current and
// restores the previous current context on exit. Never throws. When active()
// is false the caller must not touch resources owned by `context`.
class ScopedCurrentContext {
  public:
    // Inline so standalone owners can use this guard without depending on the
    // archive containing the process-global ContextOwner implementation.
    explicit ScopedCurrentContext(CUcontext context) noexcept {
        if (context == nullptr) {
            return;
        }
        CUcontext current = nullptr;
        status_ = cuCtxGetCurrent(&current);
        if (status_ != CUDA_SUCCESS || current == context) {
            return;
        }
        status_ = cuCtxPushCurrent(context);
        pushed_ = status_ == CUDA_SUCCESS;
    }
    ~ScopedCurrentContext() {
        if (pushed_) {
            CUcontext popped = nullptr;
            static_cast<void>(cuCtxPopCurrent(&popped));
        }
    }
    ScopedCurrentContext(const ScopedCurrentContext&) = delete;
    ScopedCurrentContext& operator=(const ScopedCurrentContext&) = delete;

    bool active() const {
        return status_ == CUDA_SUCCESS;
    }
    CUresult status() const {
        return status_;
    }

  private:
    CUresult status_ = CUDA_ERROR_INVALID_CONTEXT;
    bool pushed_ = false;
};

} // namespace dexinf::cuda

#endif // DEXINF_CUDA_CONTEXT_H_

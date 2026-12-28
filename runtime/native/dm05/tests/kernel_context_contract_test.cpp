// CPU-only contract test for DM05 AOT module ownership. The checked-in
// generated loaders, the exact-b704 Flex driver and dm05_kernels.cpp are linked
// against an in-process fake CUDA driver with two contexts on different
// devices. Checks: loaders query the current context's device, modules are
// shared only within the owning context, the last release unloads under the
// owner and restores the caller, and an unenterable owner is never unloaded
// from another context nor reused. No GPU work is executed.
#include "dm05_kernels.h"

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

struct FakeContext {
    CUdevice device = 0;
    bool enterable = true;
};

struct FakeModule {
    CUcontext owner = nullptr;
    bool loaded = false;
};

int context_storage[2];
const CUcontext kGpu3 = reinterpret_cast<CUcontext>(&context_storage[0]);
const CUcontext kGpu0 = reinterpret_cast<CUcontext>(&context_storage[1]);

struct FakeDriver {
    std::map<CUcontext, FakeContext> contexts{{kGpu3, {3, true}}, {kGpu0, {0, true}}};
    CUcontext current = nullptr;
    std::vector<CUcontext> stack;
    std::map<std::uintptr_t, FakeModule> modules;
    std::uintptr_t next_module = 0x1000;
    int loads = 0;
    int fail_load_number = 0; // 1-based cuModuleLoadData call to fail
    int unloads = 0;
    int wrong_context_unloads = 0;
    int attribute_queries = 0;
    int wrong_device_attribute_queries = 0;
    int pushes = 0;
    int pops = 0;
};

FakeDriver fake;
int failures = 0;

#define EXPECT(condition)                                                                          \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__,            \
                         #condition);                                                              \
            ++failures;                                                                            \
        }                                                                                          \
    } while (false)

#define EXPECT_EQ(actual, expected)                                                                \
    do {                                                                                           \
        const long long actual_value = (actual);                                                   \
        const long long expected_value = (expected);                                               \
        if (actual_value != expected_value) {                                                      \
            std::fprintf(stderr, "%s:%d: %s == %lld, expected %lld\n", __FILE__, __LINE__,         \
                         #actual, actual_value, expected_value);                                   \
            ++failures;                                                                            \
        }                                                                                          \
    } while (false)

template <typename Exception, typename Function> bool Throws(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

int LiveModules(CUcontext owner) {
    int count = 0;
    for (const auto& [handle, module] : fake.modules) {
        static_cast<void>(handle);
        count += module.loaded && module.owner == owner ? 1 : 0;
    }
    return count;
}

} // namespace

extern "C" {

CUresult cuGetErrorString(CUresult, const char** text) {
    *text = "fake driver error";
    return CUDA_SUCCESS;
}

CUresult cuGetErrorName(CUresult, const char** text) {
    *text = "CUDA_ERROR_FAKE";
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext* context) {
    *context = fake.current;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice* device) {
    if (fake.current == nullptr)
        return CUDA_ERROR_INVALID_CONTEXT;
    *device = fake.contexts.at(fake.current).device;
    return CUDA_SUCCESS;
}

CUresult cuCtxPushCurrent(CUcontext context) {
    ++fake.pushes;
    const auto found = fake.contexts.find(context);
    if (found == fake.contexts.end() || !found->second.enterable) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    fake.stack.push_back(fake.current);
    fake.current = context;
    return CUDA_SUCCESS;
}

CUresult cuCtxPopCurrent(CUcontext* context) {
    ++fake.pops;
    if (fake.stack.empty())
        return CUDA_ERROR_INVALID_CONTEXT;
    *context = fake.current;
    fake.current = fake.stack.back();
    fake.stack.pop_back();
    return CUDA_SUCCESS;
}

CUresult cuModuleLoadData(CUmodule* module, const void*) {
    if (fake.current == nullptr)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (++fake.loads == fake.fail_load_number)
        return CUDA_ERROR_OUT_OF_MEMORY;
    const std::uintptr_t handle = fake.next_module;
    fake.next_module += 0x10;
    fake.modules[handle] = {fake.current, true};
    *module = reinterpret_cast<CUmodule>(handle);
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char*) {
    *function = reinterpret_cast<CUfunction>(reinterpret_cast<std::uintptr_t>(module) + 1);
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule module) {
    const auto found = fake.modules.find(reinterpret_cast<std::uintptr_t>(module));
    if (found == fake.modules.end() || !found->second.loaded) {
        return CUDA_ERROR_INVALID_HANDLE;
    }
    ++fake.unloads;
    if (found->second.owner != fake.current)
        ++fake.wrong_context_unloads;
    found->second.loaded = false;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int* value, CUdevice_attribute, CUdevice device) {
    ++fake.attribute_queries;
    if (fake.current == nullptr || fake.contexts.at(fake.current).device != device) {
        ++fake.wrong_device_attribute_queries;
    }
    *value = 101376;
    return CUDA_SUCCESS;
}

CUresult cuFuncSetCacheConfig(CUfunction, CUfunc_cache) {
    return CUDA_SUCCESS;
}

CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int) {
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
                        unsigned int, unsigned int, unsigned int, CUstream, void**, void**) {
    return CUDA_ERROR_NOT_SUPPORTED;
}

} // extern "C"

int main() {
    // Every generated Triton loader (85 checked-in .c files) runs once across
    // both suffix profiles; each must query the current context's device.
    constexpr int kGeneratedTritonLoaders = 85;

    // No current context: nothing is loaded or counted.
    EXPECT(Throws<std::runtime_error>([] { dm05::AcquireDm05Kernels(10); }));
    EXPECT(fake.loads == 0);
    EXPECT(Throws<std::logic_error>([] { dm05::RequireDm05KernelContext(); }));

    // A failed exact-b704 load leaves no cached handle for another context.
    fake.current = kGpu3;
    fake.fail_load_number = 2;
    EXPECT(Throws<std::runtime_error>([] { dm05::AcquireDm05Kernels(10); }));
    EXPECT(LiveModules(kGpu3) == 0);
    EXPECT(fake.wrong_context_unloads == 0);
    fake.fail_load_number = 0;
    fake.loads = 0;
    fake.unloads = 0;

    // First owner: GPU 3's context. Sharing within it, including RoboTwin.
    dm05::AcquireDm05Kernels(10);
    const int chunk10_loads = fake.loads;
    EXPECT(chunk10_loads > 2);
    EXPECT(LiveModules(kGpu3) == chunk10_loads);
    dm05::AcquireDm05Kernels(50);
    EXPECT_EQ(fake.attribute_queries, kGeneratedTritonLoaders);
    EXPECT_EQ(fake.wrong_device_attribute_queries, 0);
    dm05::RequireDm05KernelContext();

    // Another GPU's context is rejected before loading or counting.
    fake.current = kGpu0;
    const int loads_before_rejection = fake.loads;
    EXPECT(Throws<std::runtime_error>([] { dm05::AcquireDm05Kernels(10); }));
    EXPECT(Throws<std::runtime_error>([] { dm05::RequireDm05KernelContext(); }));
    EXPECT(fake.loads == loads_before_rejection);

    // Releases from GPU 0's thread: the first only decrements; the last unloads
    // every module under GPU 3's context and restores GPU 0's context.
    dm05::ReleaseDm05Kernels();
    EXPECT(fake.unloads == 0);
    dm05::ReleaseDm05Kernels();
    EXPECT(LiveModules(kGpu3) == 0);
    EXPECT(fake.unloads == fake.loads);
    EXPECT(fake.wrong_context_unloads == 0);
    EXPECT(fake.current == kGpu0);
    EXPECT(fake.stack.empty());
    EXPECT(fake.pushes == 1 && fake.pops == 1);
    EXPECT(Throws<std::logic_error>([] { dm05::ReleaseDm05Kernels(); }));

    // GPU 0 may own the modules next; its loaders query device 0.
    dm05::AcquireDm05Kernels(10);
    EXPECT(LiveModules(kGpu0) == chunk10_loads);
    EXPECT(fake.wrong_device_attribute_queries == 0);

    dm05::RequireDm05KernelContext();
    dm05::ReleaseDm05Kernels();
    EXPECT(LiveModules(kGpu0) == 0);
    EXPECT_EQ(fake.wrong_context_unloads, 0);
    EXPECT_EQ(fake.wrong_device_attribute_queries, 0);

    // An owner that can no longer be entered is never unloaded from GPU 3, and
    // its handles (some loaders cache them) are never reused by a later owner.
    dm05::AcquireDm05Kernels(10);
    fake.contexts.at(kGpu0).enterable = false;
    fake.current = kGpu3;
    const int unloads_before_loss = fake.unloads;
    const int loads_before_loss = fake.loads;
    dm05::ReleaseDm05Kernels();
    EXPECT_EQ(fake.unloads, unloads_before_loss);
    EXPECT(fake.current == kGpu3);
    EXPECT(fake.stack.empty());
    EXPECT(Throws<std::runtime_error>([] { dm05::AcquireDm05Kernels(10); }));
    EXPECT_EQ(fake.loads, loads_before_loss);
    EXPECT_EQ(fake.wrong_context_unloads, 0);

    if (failures != 0) {
        std::fprintf(stderr, "%d expectation(s) failed\n", failures);
        return 1;
    }
    std::printf("DM05 kernel context contract: ok (%d loads)\n", fake.loads);
    return 0;
}

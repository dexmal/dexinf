// CPU-only contract test for dexinf::cuda::CublasLtHandle and ScaledGemmPlan.
// cuBLASLt, cuBLAS, cudart and the driver context API are replaced by
// in-process fakes that record every call (and the current context), so this checks the exact descriptor, heuristic and launch
// configuration handed to cuBLASLt for both existing scaled-GEMM consumers
// (MR5 DM05 Thor FP8/NVFP4, MR11 PI0.5 FP8 host / NVFP4 device alpha-beta).
// It does not execute or validate any GPU arithmetic.
#include "dexinf/cuda/cublaslt_handle.h"
#include "dexinf/cuda/scaled_gemm.h"

#include <cublas_v2.h>
#include <cuda.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Layout {
    cudaDataType type{};
    std::uint64_t rows = 0;
    std::uint64_t columns = 0;
    std::int64_t ld = 0;
};

struct Attribute {
    int key = 0;
    std::vector<unsigned char> bytes;
};

struct HeuristicCall {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    int requested = 0;
};

struct MatmulCall {
    cublasLtMatmulDesc_t operation = nullptr;
    const void* alpha = nullptr;
    const void* a = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    const void* b = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    const void* beta = nullptr;
    const void* c = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;
    void* d = nullptr;
    cublasLtMatrixLayout_t d_layout = nullptr;
    cublasLtMatmulAlgo_t algorithm{};
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    cudaStream_t stream = nullptr;
    // Host-mode scalars are copied during the call: their storage may end when
    // cublasLtMatmul returns. Device-mode scalars stay opaque addresses.
    bool host_scalars = false;
    float host_alpha = 0.0F;
    float host_beta = 0.0F;
};

CUcontext PrimaryContext(int device) {
    return reinterpret_cast<CUcontext>(static_cast<std::uintptr_t>(0x100 + device));
}
const CUcontext kUserContext = reinterpret_cast<CUcontext>(0x9000);

struct FakeCuda {
    int device = 0;
    CUcontext current = PrimaryContext(0);
    std::vector<CUcontext> context_stack;
    bool fail_query = false;
    bool fail_push = false;
    bool fail_set_device = false;
    int set_device_calls = 0;
    int pushes = 0;
    bool fail_malloc = false;
    int available_algorithms = 32;
    cublasStatus_t algorithm_state = CUBLAS_STATUS_SUCCESS;
    std::uintptr_t next_allocation = 0x10000;
    int live_handles = 0;
    int live_operations = 0;
    int live_layouts = 0;
    int live_preferences = 0;
    int operation_creates = 0;
    std::vector<std::pair<void*, CUcontext>> frees; // pointer, current context
    std::vector<CUcontext> handle_destroy_contexts;
    std::map<cublasLtMatmulDesc_t, std::pair<cublasComputeType_t, cudaDataType_t>> operation_types;
    std::map<cublasLtMatmulDesc_t, std::vector<Attribute>> attributes;
    std::map<cublasLtMatrixLayout_t, Layout> layouts;
    std::map<cublasLtMatmulPreference_t, std::uint64_t> preference_workspace;
    std::vector<HeuristicCall> heuristics;
    std::vector<MatmulCall> matmuls;

    void Reset() {
        *this = FakeCuda{};
    }
};

FakeCuda fake;
int failures = 0;

#define EXPECT(condition)                                                                          \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__,            \
                         #condition);                                                              \
            ++failures;                                                                            \
        }                                                                                          \
    } while (false)

} // namespace

extern "C" {

// cuda.h maps these names to the _v2 driver entry points.
CUresult cuCtxGetCurrent(CUcontext* context) {
    if (fake.fail_query)
        return CUDA_ERROR_INVALID_CONTEXT;
    *context = fake.current;
    return CUDA_SUCCESS;
}

CUresult cuCtxPushCurrent(CUcontext context) {
    ++fake.pushes;
    if (fake.fail_push)
        return CUDA_ERROR_INVALID_CONTEXT;
    fake.context_stack.push_back(fake.current);
    fake.current = context;
    return CUDA_SUCCESS;
}

CUresult cuCtxPopCurrent(CUcontext* context) {
    if (fake.context_stack.empty())
        return CUDA_ERROR_INVALID_CONTEXT;
    *context = fake.current;
    fake.current = fake.context_stack.back();
    fake.context_stack.pop_back();
    return CUDA_SUCCESS;
}

cudaError_t cudaGetDevice(int* device) {
    *device = fake.device;
    return cudaSuccess;
}

// Like CUDA 12+: selects the device and makes its primary context current.
cudaError_t cudaSetDevice(int device) {
    ++fake.set_device_calls;
    if (fake.fail_set_device)
        return cudaErrorInvalidDevice;
    fake.device = device;
    fake.current = PrimaryContext(device);
    return cudaSuccess;
}

cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
    if (fake.fail_malloc || bytes == 0) {
        return cudaErrorMemoryAllocation;
    }
    *pointer = reinterpret_cast<void*>(fake.next_allocation);
    fake.next_allocation += 0x1000;
    return cudaSuccess;
}

cudaError_t cudaFree(void* pointer) {
    fake.frees.emplace_back(pointer, fake.current);
    return cudaSuccess;
}

const char* cudaGetErrorString(cudaError_t) {
    return "fake CUDA error";
}

const char* cublasGetStatusString(cublasStatus_t status) {
    return status == CUBLAS_STATUS_SUCCESS ? "CUBLAS_STATUS_SUCCESS"
                                           : "CUBLAS_STATUS_NOT_SUPPORTED";
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t* handle) {
    static int storage = 0;
    *handle = reinterpret_cast<cublasLtHandle_t>(&storage);
    ++fake.live_handles;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t) {
    --fake.live_handles;
    fake.handle_destroy_contexts.push_back(fake.current);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* operation,
                                        cublasComputeType_t compute, cudaDataType_t scale) {
    *operation = new cublasLtMatmulDescOpaque_t{};
    fake.operation_types[*operation] = {compute, scale};
    ++fake.live_operations;
    ++fake.operation_creates;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t operation) {
    delete operation;
    --fake.live_operations;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t operation,
                                              cublasLtMatmulDescAttributes_t key, const void* value,
                                              std::size_t bytes) {
    const auto* begin = static_cast<const unsigned char*>(value);
    fake.attributes[operation].push_back(
        {static_cast<int>(key), std::vector<unsigned char>(begin, begin + bytes)});
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* layout, cudaDataType type,
                                          std::uint64_t rows, std::uint64_t columns,
                                          std::int64_t ld) {
    *layout = new cublasLtMatrixLayoutOpaque_t{};
    fake.layouts[*layout] = {type, rows, columns, ld};
    ++fake.live_layouts;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t layout) {
    delete layout;
    --fake.live_layouts;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* preference) {
    *preference = new cublasLtMatmulPreferenceOpaque_t{};
    ++fake.live_preferences;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t preference) {
    delete preference;
    --fake.live_preferences;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t preference,
                                                    cublasLtMatmulPreferenceAttributes_t key,
                                                    const void* value, std::size_t bytes) {
    if (key == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES && bytes == sizeof(std::uint64_t)) {
        std::uint64_t workspace = 0;
        std::memcpy(&workspace, value, sizeof(workspace));
        fake.preference_workspace[preference] = workspace;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t operation,
                                              cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                                              cublasLtMatrixLayout_t c, cublasLtMatrixLayout_t d,
                                              cublasLtMatmulPreference_t, int requested,
                                              cublasLtMatmulHeuristicResult_t* results,
                                              int* count) {
    fake.heuristics.push_back({operation, a, b, c, d, requested});
    *count = requested < fake.available_algorithms ? requested : fake.available_algorithms;
    for (int i = 0; i < *count; ++i) {
        results[i] = {};
        results[i].algo.data[0] = 1000U + static_cast<unsigned>(i);
        results[i].state = fake.algorithm_state;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t operation, const void* alpha,
                              const void* a, cublasLtMatrixLayout_t a_layout, const void* b,
                              cublasLtMatrixLayout_t b_layout, const void* beta, const void* c,
                              cublasLtMatrixLayout_t c_layout, void* d,
                              cublasLtMatrixLayout_t d_layout,
                              const cublasLtMatmulAlgo_t* algorithm, void* workspace,
                              std::size_t workspace_bytes, cudaStream_t stream) {
    MatmulCall call{operation, alpha, a,        a_layout,   b,         b_layout,        beta,  c,
                    c_layout,  d,     d_layout, *algorithm, workspace, workspace_bytes, stream};
    std::int32_t pointer_mode = CUBLASLT_POINTER_MODE_HOST;
    for (const auto& attribute : fake.attributes[operation]) {
        if (attribute.key == static_cast<int>(CUBLASLT_MATMUL_DESC_POINTER_MODE) &&
            attribute.bytes.size() == sizeof(pointer_mode)) {
            std::memcpy(&pointer_mode, attribute.bytes.data(), sizeof(pointer_mode));
        }
    }
    if (pointer_mode == CUBLASLT_POINTER_MODE_HOST) {
        call.host_scalars = true;
        std::memcpy(&call.host_alpha, alpha, sizeof(call.host_alpha));
        std::memcpy(&call.host_beta, beta, sizeof(call.host_beta));
    }
    fake.matmuls.push_back(call);
    return CUBLAS_STATUS_SUCCESS;
}

} // extern "C"

namespace {

using dexinf::cuda::CublasLtHandle;
using dexinf::cuda::ScaledGemmBindings;
using dexinf::cuda::ScaledGemmFormat;
using dexinf::cuda::ScaledGemmOptions;
using dexinf::cuda::ScaledGemmOutput;
using dexinf::cuda::ScaledGemmPlan;
using dexinf::cuda::ScaledGemmScalars;
using dexinf::cuda::ScaledGemmShape;

template <typename T> Attribute Attr(cublasLtMatmulDescAttributes_t key, T value) {
    const auto* begin = reinterpret_cast<const unsigned char*>(&value);
    return {static_cast<int>(key), std::vector<unsigned char>(begin, begin + sizeof(T))};
}

bool SameAttributes(const std::vector<Attribute>& actual, const std::vector<Attribute>& expected) {
    if (actual.size() != expected.size())
        return false;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i].key != expected[i].key || actual[i].bytes != expected[i].bytes) {
            return false;
        }
    }
    return true;
}

bool SameLayout(cublasLtMatrixLayout_t layout, cudaDataType type, std::uint64_t rows,
                std::uint64_t columns, std::int64_t ld) {
    const auto found = fake.layouts.find(layout);
    return found != fake.layouts.end() && found->second.type == type &&
           found->second.rows == rows && found->second.columns == columns && found->second.ld == ld;
}

const void* const kInputScale = reinterpret_cast<const void*>(0xA100);
const void* const kWeightScale = reinterpret_cast<const void*>(0xB200);
const float* const kDeviceAlphaBeta = reinterpret_cast<const float*>(0xC300);
const void* const kInput = reinterpret_cast<const void*>(0xD400);
const void* const kWeight = reinterpret_cast<const void*>(0xE500);
void* const kOutput = reinterpret_cast<void*>(0xF600);
const cudaStream_t kStream = reinterpret_cast<cudaStream_t>(0x7700);

struct Expected {
    cudaDataType operand;
    cudaDataType output;
    std::int32_t scale_mode;
    bool device_scalars;
    int heuristic_index;
    float host_alpha;
};

// One plan per MR configuration: checks Create's full cuBLASLt configuration
// and one Run's launch arguments.
void CheckConfiguration(const char* name, CublasLtHandle& handle, const ScaledGemmShape& shape,
                        const ScaledGemmBindings& bindings, const ScaledGemmOptions& options,
                        const Expected& expected) {
    std::fprintf(stderr, "configuration: %s\n", name);
    fake.attributes.clear();
    fake.heuristics.clear();
    fake.matmuls.clear();
    std::string error;
    auto plan = ScaledGemmPlan::Create(handle, shape, bindings, options, &error);
    EXPECT(plan != nullptr);
    if (plan == nullptr) {
        std::fprintf(stderr, "  create failed: %s\n", error.c_str());
        return;
    }
    EXPECT(fake.live_preferences == 0);
    EXPECT(fake.operation_types.size() >= 1);
    EXPECT(fake.heuristics.size() == 1);
    const auto& heuristic = fake.heuristics.front();
    const auto types = fake.operation_types.at(heuristic.operation);
    EXPECT(types.first == CUBLAS_COMPUTE_32F);
    EXPECT(types.second == CUDA_R_32F);

    std::vector<Attribute> attributes{Attr(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T),
                                      Attr(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N)};
    if (expected.device_scalars) {
        attributes.push_back(Attr(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_DEVICE));
    }
    attributes.push_back(Attr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, kWeightScale));
    attributes.push_back(Attr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, kInputScale));
    attributes.push_back(Attr(CUBLASLT_MATMUL_DESC_FAST_ACCUM, static_cast<std::int8_t>(0)));
    attributes.push_back(Attr(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, expected.scale_mode));
    attributes.push_back(Attr(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, expected.scale_mode));
    EXPECT(SameAttributes(fake.attributes[heuristic.operation], attributes));

    EXPECT(SameLayout(heuristic.a, expected.operand, shape.inner, shape.columns, shape.inner));
    EXPECT(SameLayout(heuristic.b, expected.operand, shape.inner, shape.rows, shape.inner));
    EXPECT(SameLayout(heuristic.c, expected.output, shape.columns, shape.rows, shape.columns));
    EXPECT(heuristic.c == heuristic.d);
    EXPECT(heuristic.requested == expected.heuristic_index + 1);
    EXPECT(plan->descriptor().selected_algorithm == expected.heuristic_index);

    EXPECT(plan->Run(kInput, kWeight, kOutput, kStream, &error));
    EXPECT(fake.matmuls.size() == 1);
    if (fake.matmuls.size() != 1)
        return;
    const auto& call = fake.matmuls.front();
    EXPECT(call.operation == heuristic.operation);
    EXPECT(call.a == kWeight && call.a_layout == heuristic.a);
    EXPECT(call.b == kInput && call.b_layout == heuristic.b);
    EXPECT(call.c == kOutput && call.c_layout == heuristic.c);
    EXPECT(call.d == kOutput && call.d_layout == heuristic.d);
    EXPECT(call.algorithm.data[0] == 1000U + static_cast<unsigned>(expected.heuristic_index));
    EXPECT(call.workspace == handle.workspace());
    EXPECT(call.workspace_bytes == handle.workspace_bytes());
    EXPECT(call.stream == kStream);
    if (expected.device_scalars) {
        // Device scalars are compared as addresses and never dereferenced.
        EXPECT(!call.host_scalars);
        EXPECT(call.alpha == kDeviceAlphaBeta);
        EXPECT(call.beta == kDeviceAlphaBeta + 1);
    } else {
        // Values captured inside the fake call, not read after Run returned.
        EXPECT(call.host_scalars);
        EXPECT(std::memcmp(&call.host_alpha, &expected.host_alpha, sizeof(call.host_alpha)) == 0);
        EXPECT(call.host_beta == 0.0F);
        EXPECT(!std::signbit(call.host_beta));
    }
    plan.reset();
    EXPECT(fake.live_operations == 0);
    EXPECT(fake.live_layouts == 0);
}

void TestMrConfigurations() {
    fake.Reset();
    fake.device = 0;
    std::string error;
    auto handle = CublasLtHandle::Create(64ULL << 20U, &error);
    EXPECT(handle != nullptr);
    if (handle == nullptr)
        return;
    EXPECT(fake.preference_workspace.empty());

    const ScaledGemmBindings host{kInputScale, kWeightScale, nullptr};
    const ScaledGemmBindings device{kInputScale, kWeightScale, kDeviceAlphaBeta};
    constexpr auto kFp8 = static_cast<std::int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
    constexpr auto kNvfp4 = static_cast<std::int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);

    // MR5 qkv: ScaledGemmPlan(ctx, b, 4096, 2560, fp4=false, fp16=false, ..., 1.0F, h0)
    ScaledGemmOptions options;
    options.heuristic_index = 3;
    CheckConfiguration("mr5-fp8-bf16-heuristic", *handle, {704, 4096, 2560}, host, options,
                       {CUDA_R_8F_E4M3, CUDA_R_16BF, kFp8, false, 3, 1.0F});

    // MR5 o-proj: fp16_output=true.
    options = {};
    options.output = ScaledGemmOutput::kFp16;
    options.heuristic_index = 1;
    CheckConfiguration("mr5-fp8-fp16", *handle, {704, 2560, 2048}, host, options,
                       {CUDA_R_8F_E4M3, CUDA_R_16F, kFp8, false, 1, 1.0F});

    // MR5 MLP: fp4=true, global alpha = input_global * weight_global.
    options = {};
    options.format = ScaledGemmFormat::kNvfp4E2M1Block16Scale;
    options.host_alpha = 0.37109375F * 1.5F;
    options.heuristic_index = 31;
    CheckConfiguration("mr5-nvfp4-host-alpha", *handle, {704, 10240, 2560}, host, options,
                       {CUDA_R_4F_E2M1, CUDA_R_16BF, kNvfp4, false, 31, 0.37109375F * 1.5F});

    // MR11 FP8 projection: ScaledGemmPlan(ctx, rows, n, k, false, s_in, s_w).
    options = {};
    CheckConfiguration("mr11-fp8-host", *handle, {816, 2048, 2048}, host, options,
                       {CUDA_R_8F_E4M3, CUDA_R_16BF, kFp8, false, 0, 1.0F});

    // MR11 NVFP4 graph mode: (..., true, scales, w_scales, 1.f, alpha_beta).
    options = {};
    options.format = ScaledGemmFormat::kNvfp4E2M1Block16Scale;
    options.scalars = ScaledGemmScalars::kDeviceAlphaBeta;
    CheckConfiguration("mr11-nvfp4-device-alpha-beta", *handle, {64, 4096, 1024}, device, options,
                       {CUDA_R_4F_E2M1, CUDA_R_16BF, kNvfp4, true, 0, 1.0F});

    EXPECT(!fake.preference_workspace.empty());
    for (const auto& [preference, bytes] : fake.preference_workspace) {
        static_cast<void>(preference);
        EXPECT(bytes == (64ULL << 20U));
    }
    EXPECT(fake.live_preferences == 0);
}

// Invalid policies fail before any cuBLASLt object exists.
void TestRejectedOptions() {
    fake.Reset();
    std::string error;
    auto handle = CublasLtHandle::Create(1U << 20U, &error);
    EXPECT(handle != nullptr);
    if (handle == nullptr)
        return;
    const ScaledGemmBindings host{kInputScale, kWeightScale, nullptr};
    const ScaledGemmBindings device{kInputScale, kWeightScale, kDeviceAlphaBeta};
    const ScaledGemmShape shape{16, 64, 64};
    const auto rejected = [&](const ScaledGemmShape& s, const ScaledGemmBindings& b,
                              const ScaledGemmOptions& o, const char* message) {
        error.clear();
        EXPECT(ScaledGemmPlan::Create(*handle, s, b, o, &error) == nullptr);
        EXPECT(error.find(message) != std::string::npos);
        if (error.find(message) == std::string::npos) {
            std::fprintf(stderr, "  unexpected error: %s\n", error.c_str());
        }
    };
    ScaledGemmOptions options;
    options.heuristic_index = 32;
    rejected(shape, host, options, "heuristic index");
    options.heuristic_index = -1;
    rejected(shape, host, options, "heuristic index");
    options = {};
    rejected({0, 64, 64}, host, options, "dimensions");
    rejected(shape, {nullptr, kWeightScale, nullptr}, options, "scale pointers");
    rejected(shape, device, options, "requires device alpha/beta mode");
    options.host_alpha = std::numeric_limits<float>::quiet_NaN();
    rejected(shape, host, options, "finite");
    options = {};
    options.scalars = ScaledGemmScalars::kDeviceAlphaBeta;
    rejected(shape, host, options, "requires device_alpha_beta");
    options.host_alpha = 2.0F;
    rejected(shape, device, options, "host alpha is unused");
    options = {};
    options.format = static_cast<ScaledGemmFormat>(7);
    rejected(shape, host, options, "operand format");
    options = {};
    options.output = static_cast<ScaledGemmOutput>(7);
    rejected(shape, host, options, "output type");
    EXPECT(fake.operation_creates == 0);
    EXPECT(fake.heuristics.empty());

    // Device affinity: a plan is only created on the handle's device.
    fake.device = 3;
    rejected(shape, host, {}, "belongs to CUDA device 0");
    fake.device = 0;
    fake.current = kUserContext; // same ordinal, different driver context
    rejected(shape, host, {}, "another CUDA context");
    EXPECT(fake.operation_creates == 0);
    fake.current = PrimaryContext(0);

    // An unavailable heuristic rank or rejected algorithm releases everything.
    fake.available_algorithms = 2;
    options = {};
    options.heuristic_index = 2;
    rejected(shape, host, options, "requested heuristic is unavailable");
    fake.available_algorithms = 32;
    fake.algorithm_state = CUBLAS_STATUS_NOT_SUPPORTED;
    rejected(shape, host, {}, "validate matmul algorithm");
    EXPECT(fake.live_operations == 0);
    EXPECT(fake.live_layouts == 0);
    EXPECT(fake.live_preferences == 0);
    fake.algorithm_state = CUBLAS_STATUS_SUCCESS;

    auto plan = ScaledGemmPlan::Create(*handle, shape, host, {}, &error);
    EXPECT(plan != nullptr);
    if (plan != nullptr) {
        EXPECT(!plan->Run(nullptr, kWeight, kOutput, kStream, &error));
        // Launch affinity: a foreign context with the same ordinal, or another
        // device, is rejected before cublasLtMatmul is reached.
        fake.current = kUserContext;
        error.clear();
        EXPECT(!plan->Run(kInput, kWeight, kOutput, kStream, &error));
        EXPECT(error.find("another CUDA context") != std::string::npos);
        fake.current = PrimaryContext(0);
        fake.device = 4;
        EXPECT(!plan->Run(kInput, kWeight, kOutput, kStream, &error));
        fake.device = 0;
        EXPECT(fake.matmuls.empty());
        EXPECT(plan->Run(kInput, kWeight, kOutput, kStream, &error));
        EXPECT(fake.matmuls.size() == 1);
    }
}

void TestHandleOwnership() {
    std::string error;
    // Owner is the exact context; teardown from another device/context enters
    // it, cleans up there and restores the caller's exact context.
    fake.Reset();
    static_cast<void>(cudaSetDevice(2));
    fake.set_device_calls = 0;
    auto handle = CublasLtHandle::Create(64ULL << 20U, &error);
    EXPECT(handle != nullptr);
    if (handle == nullptr)
        return;
    EXPECT(handle->device() == 2);
    EXPECT(handle->workspace() != nullptr);
    EXPECT(handle->workspace_bytes() == (64ULL << 20U));
    EXPECT(handle->CheckCurrentDevice(&error));
    void* const workspace = handle->workspace();
    static_cast<void>(cudaSetDevice(5));
    EXPECT(!handle->CheckCurrentDevice(&error));
    EXPECT(error.find("belongs to CUDA device 2") != std::string::npos);
    const int set_calls = fake.set_device_calls;
    handle.reset();
    EXPECT(fake.current == PrimaryContext(5) && fake.context_stack.empty());
    EXPECT(fake.set_device_calls == set_calls);
    EXPECT(fake.frees.size() == 1);
    EXPECT(fake.frees.front().first == workspace);
    EXPECT(fake.frees.front().second == PrimaryContext(2));
    EXPECT(fake.handle_destroy_contexts.size() == 1);
    EXPECT(fake.handle_destroy_contexts.front() == PrimaryContext(2));
    EXPECT(fake.live_handles == 0);

    // Same ordinal, different driver context: rejected for use; teardown still
    // happens only in the owning context.
    fake.Reset();
    handle = CublasLtHandle::Create(256, &error);
    fake.current = kUserContext;
    error.clear();
    EXPECT(!handle->CheckCurrentDevice(&error));
    EXPECT(error.find("another CUDA context") != std::string::npos);
    handle.reset();
    EXPECT(fake.frees.size() == 1 && fake.frees.front().second == PrimaryContext(0));
    EXPECT(fake.handle_destroy_contexts.size() == 1 &&
           fake.handle_destroy_contexts.front() == PrimaryContext(0));
    EXPECT(fake.current == kUserContext && fake.context_stack.empty());

    // Teardown with no current context restores "no context".
    fake.Reset();
    handle = CublasLtHandle::Create(256, &error);
    fake.current = nullptr;
    handle.reset();
    EXPECT(fake.frees.size() == 1 && fake.handle_destroy_contexts.size() == 1);
    EXPECT(fake.handle_destroy_contexts.front() == PrimaryContext(0));
    EXPECT(fake.current == nullptr && fake.context_stack.empty());

    // Same-context teardown never pushes or switches devices.
    fake.Reset();
    handle = CublasLtHandle::Create(0, &error);
    EXPECT(handle != nullptr && handle->workspace() == nullptr);
    handle.reset();
    EXPECT(fake.pushes == 0 && fake.set_device_calls == 0);
    EXPECT(fake.frees.empty() && fake.live_handles == 0);

    // A failed context query or push at teardown performs zero cleanup calls
    // (resources leak rather than being freed from an unverified context).
    fake.Reset();
    handle = CublasLtHandle::Create(256, &error);
    fake.fail_query = true;
    handle.reset();
    EXPECT(fake.frees.empty() && fake.handle_destroy_contexts.empty());
    EXPECT(fake.current == PrimaryContext(0) && fake.context_stack.empty());
    fake.Reset();
    handle = CublasLtHandle::Create(256, &error);
    fake.current = kUserContext;
    fake.fail_push = true;
    handle.reset();
    EXPECT(fake.frees.empty() && fake.handle_destroy_contexts.empty());
    EXPECT(fake.current == kUserContext && fake.context_stack.empty());

    // Creation without a current context initializes the selected primary
    // context once; failure to do so (or to query) creates nothing.
    fake.Reset();
    fake.current = nullptr;
    handle = CublasLtHandle::Create(0, &error);
    EXPECT(handle != nullptr);
    EXPECT(fake.set_device_calls == 1 && fake.current == PrimaryContext(0));
    EXPECT(handle != nullptr && handle->CheckCurrentDevice(&error));
    handle.reset();
    EXPECT(fake.handle_destroy_contexts.size() == 1);
    fake.Reset();
    fake.current = nullptr;
    fake.fail_set_device = true;
    EXPECT(CublasLtHandle::Create(256, &error) == nullptr);
    EXPECT(fake.live_handles == 0 && fake.frees.empty() && fake.current == nullptr);
    fake.Reset();
    fake.fail_query = true;
    EXPECT(CublasLtHandle::Create(256, &error) == nullptr);
    EXPECT(fake.live_handles == 0 && fake.frees.empty());

    // Workspace failure keeps the existing message and releases the handle in
    // the owning context.
    fake.Reset();
    fake.fail_malloc = true;
    error.clear();
    EXPECT(CublasLtHandle::Create(64ULL << 20U, &error) == nullptr);
    EXPECT(error == "cannot allocate cuBLASLt workspace: fake CUDA error");
    EXPECT(fake.live_handles == 0 && fake.frees.empty());
    EXPECT(fake.handle_destroy_contexts.size() == 1 &&
           fake.handle_destroy_contexts.front() == PrimaryContext(0));
}

} // namespace

int main() {
    TestMrConfigurations();
    TestRejectedOptions();
    TestHandleOwnership();
    if (failures != 0) {
        std::fprintf(stderr, "%d expectation(s) failed\n", failures);
        return 1;
    }
    std::printf("scaled GEMM / cuBLASLt handle contract: ok\n");
    return 0;
}

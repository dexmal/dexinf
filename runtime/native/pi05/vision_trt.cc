#include "vision_trt.h"

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_error;

void SetThreadError(std::string value) {
    g_error = std::move(value);
}

std::string CudaError(const char* operation, cudaError_t status) {
    return std::string(operation) + ": " + cudaGetErrorString(status);
}

bool ShapeEquals(const nvinfer1::Dims& dims, std::initializer_list<int32_t> expected) {
    if (dims.nbDims != static_cast<int>(expected.size()))
        return false;
    int index = 0;
    for (int32_t value : expected) {
        if (dims.d[index++] != value)
            return false;
    }
    return true;
}

class Logger final : public nvinfer1::ILogger {
  public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity > Severity::kWARNING)
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        last_ = message == nullptr ? "TensorRT error" : message;
    }
    std::string last() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_;
    }

  private:
    mutable std::mutex mutex_;
    std::string last_;
};

struct Handle {
    std::thread::id owner = std::this_thread::get_id();
    int device = -1;
    Logger logger;
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    void* device_memory = nullptr;
    size_t device_memory_bytes = 0;
    std::string input_name;
    std::string output_name;
    cudaStream_t last_stream = nullptr;
    bool stream_dirty = false;
    bool poisoned = false;
    bool prefix = false;
    size_t rows = 0;
    size_t input_elements = 0;
    size_t output_elements = 0;
    std::string error;
};

int Fail(Handle* handle, std::string message, bool poison = false) {
    SetThreadError(message);
    if (handle != nullptr) {
        handle->error = std::move(message);
        handle->poisoned = handle->poisoned || poison;
    }
    return 1;
}

int Guard(Handle* handle) {
    if (handle == nullptr)
        return Fail(nullptr, "PI0.5 vision TRT handle is null");
    if (handle->owner != std::this_thread::get_id())
        return Fail(handle, "PI0.5 vision TRT handle used by a non-owner thread");
    if (handle->poisoned)
        return Fail(handle, "PI0.5 vision TRT handle is poisoned");
    int current = -1;
    const auto status = cudaGetDevice(&current);
    if (status != cudaSuccess)
        return Fail(handle, CudaError("cudaGetDevice", status));
    if (current != handle->device)
        return Fail(handle, "PI0.5 vision TRT handle used on the wrong CUDA device");
    return 0;
}

void Release(Handle* handle) {
    if (handle == nullptr)
        return;
    delete handle->context;
    delete handle->engine;
    delete handle->runtime;
    if (handle->device_memory != nullptr)
        cudaFree(handle->device_memory);
    delete handle;
}

bool ReadEngine(const char* path, std::vector<char>* bytes, std::string* error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        *error = std::string("cannot open TensorRT engine: ") + path;
        return false;
    }
    const std::streamsize length = stream.tellg();
    if (length <= 0 || static_cast<uint64_t>(length) > std::numeric_limits<size_t>::max()) {
        *error = "TensorRT engine has invalid size";
        return false;
    }
    stream.seekg(0);
    bytes->resize(static_cast<size_t>(length));
    if (!stream.read(bytes->data(), length)) {
        *error = "cannot read TensorRT engine";
        return false;
    }
    return true;
}

} // namespace

static int Create(const char* engine_path, int device, bool prefix, size_t rows, void** output) {
    if (output == nullptr)
        return Fail(nullptr, "PI0.5 vision TRT output handle is null");
    *output = nullptr;
    if (engine_path == nullptr || engine_path[0] == '\0' || device < 0 ||
        (prefix && rows != 544 && rows != 712 && rows != 968))
        return Fail(nullptr, "PI0.5 vision TRT create arguments are invalid");
    int prior_device = -1;
    auto status = cudaGetDevice(&prior_device);
    if (status != cudaSuccess)
        return Fail(nullptr, CudaError("cudaGetDevice", status));
    status = cudaSetDevice(device);
    if (status != cudaSuccess)
        return Fail(nullptr, CudaError("cudaSetDevice", status));

    auto* handle = new Handle();
    handle->device = device;
    handle->prefix = prefix;
    handle->rows = rows;
    handle->input_elements = prefix ? rows * 2048 : PI05_VISION_TRT_INPUT_ELEMENTS;
    handle->output_elements = prefix ? rows * 2048 : PI05_VISION_TRT_OUTPUT_ELEMENTS;
    std::vector<char> bytes;
    std::string error;
    bool ok = ReadEngine(engine_path, &bytes, &error);
    if (ok) {
        handle->runtime = nvinfer1::createInferRuntime(handle->logger);
        ok = handle->runtime != nullptr;
        if (!ok)
            error = "cannot create TensorRT runtime: " + handle->logger.last();
    }
    if (ok) {
        handle->engine = handle->runtime->deserializeCudaEngine(bytes.data(), bytes.size());
        ok = handle->engine != nullptr;
        if (!ok)
            error = "cannot deserialize TensorRT engine: " + handle->logger.last();
    }
    bytes.clear();
    bytes.shrink_to_fit();
    if (ok && handle->engine->getNbIOTensors() != 2) {
        ok = false;
        error = "PI0.5 TRT engine must have exactly two I/O tensors";
    }
    for (int index = 0; ok && index < 2; ++index) {
        const char* name = handle->engine->getIOTensorName(index);
        const auto expected_type = prefix ? nvinfer1::DataType::kBF16 : nvinfer1::DataType::kHALF;
        if (name == nullptr || handle->engine->getTensorDataType(name) != expected_type) {
            ok = false;
            error = prefix ? "PI0.5 Prefix TRT engine I/O must be named BF16"
                           : "PI0.5 vision TRT engine I/O must be named FP16";
            break;
        }
        const auto mode = handle->engine->getTensorIOMode(name);
        const auto shape = handle->engine->getTensorShape(name);
        const bool input_shape = prefix ? ShapeEquals(shape, {1, static_cast<int32_t>(rows), 2048})
                                        : ShapeEquals(shape, {2, 3, 224, 224});
        const bool output_shape = prefix ? ShapeEquals(shape, {1, static_cast<int32_t>(rows), 2048})
                                         : ShapeEquals(shape, {2, 256, 2048});
        if (mode == nvinfer1::TensorIOMode::kINPUT && input_shape && handle->input_name.empty()) {
            handle->input_name = name;
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && output_shape &&
                   handle->output_name.empty()) {
            handle->output_name = name;
        } else {
            ok = false;
            error = prefix ? "PI0.5 Prefix TRT engine I/O geometry differs"
                           : "PI0.5 vision TRT engine I/O geometry differs";
        }
    }
    if (ok && (handle->input_name.empty() || handle->output_name.empty())) {
        ok = false;
        error = "PI0.5 vision TRT input or output is missing";
    }
    if (ok) {
        handle->context = handle->engine->createExecutionContext(
            nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
        ok = handle->context != nullptr;
        if (!ok)
            error = "cannot create TensorRT execution context: " + handle->logger.last();
    }
    if (ok) {
        const int64_t memory = handle->engine->getDeviceMemorySizeV2();
        if (memory < 0 || static_cast<uint64_t>(memory) > std::numeric_limits<size_t>::max()) {
            ok = false;
            error = "TensorRT engine reports invalid device-memory size";
        } else {
            handle->device_memory_bytes = static_cast<size_t>(memory);
        }
    }
    if (ok && handle->device_memory_bytes > 0) {
        status = cudaMalloc(&handle->device_memory, handle->device_memory_bytes);
        ok = status == cudaSuccess;
        if (!ok)
            error = CudaError("cudaMalloc TensorRT context memory", status);
    }
    if (ok && handle->device_memory_bytes > 0) {
        handle->context->setDeviceMemoryV2(handle->device_memory,
                                           static_cast<int64_t>(handle->device_memory_bytes));
    }
    const auto restore = cudaSetDevice(prior_device);
    if (ok && restore != cudaSuccess) {
        ok = false;
        error = CudaError("cudaSetDevice restore", restore);
    }
    if (!ok) {
        cudaSetDevice(device);
        Release(handle);
        cudaSetDevice(prior_device);
        return Fail(nullptr, error);
    }
    handle->error.clear();
    g_error.clear();
    *output = handle;
    return 0;
}

extern "C" int pi05_vision_trt_create(const char* engine_path, int device, void** output) {
    return Create(engine_path, device, false, 0, output);
}

extern "C" int pi05_prefix_trt_create(const char* engine_path, int device, size_t rows,
                                      void** output) {
    return Create(engine_path, device, true, rows, output);
}

static int Enqueue(void* opaque, bool prefix, const uint16_t* input, size_t input_elements,
                   uint16_t* output, size_t output_elements, void* stream_pointer) {
    auto* handle = static_cast<Handle*>(opaque);
    if (Guard(handle))
        return 1;
    if (handle->prefix != prefix)
        return Fail(handle, "PI0.5 TRT handle kind differs");
    // A null cudaStream_t denotes CUDA's valid default stream.
    if (input == nullptr || output == nullptr || input_elements != handle->input_elements ||
        output_elements != handle->output_elements) {
        return Fail(handle, "PI0.5 TRT enqueue buffers or counts are invalid");
    }
    const auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
    if (handle->stream_dirty && handle->last_stream != stream) {
        const auto status = cudaStreamSynchronize(handle->last_stream);
        if (status != cudaSuccess)
            return Fail(handle, CudaError("cudaStreamSynchronize prior TRT stream", status), true);
        handle->stream_dirty = false;
    }
    if (!handle->context->setTensorAddress(handle->input_name.c_str(),
                                           const_cast<uint16_t*>(input)) ||
        !handle->context->setTensorAddress(handle->output_name.c_str(), output)) {
        return Fail(handle, "TensorRT rejected PI0.5 vision tensor address", true);
    }
    // TensorRT may have queued partial work even when enqueueV3 reports false.
    // Record the stream first so destroy always waits before releasing state.
    handle->last_stream = stream;
    handle->stream_dirty = true;
    if (!handle->context->enqueueV3(stream)) {
        return Fail(handle,
                    std::string("TensorRT PI0.5 ") + (prefix ? "Prefix" : "vision") +
                        " enqueueV3 failed: " + handle->logger.last(),
                    true);
    }
    handle->error.clear();
    g_error.clear();
    return 0;
}

extern "C" int pi05_vision_trt_enqueue(void* opaque, const uint16_t* input, size_t input_elements,
                                       uint16_t* output, size_t output_elements,
                                       void* stream_pointer) {
    return Enqueue(opaque, false, input, input_elements, output, output_elements, stream_pointer);
}

extern "C" int pi05_prefix_trt_enqueue(void* opaque, const uint16_t* input, size_t input_elements,
                                       uint16_t* output, size_t output_elements,
                                       void* stream_pointer) {
    return Enqueue(opaque, true, input, input_elements, output, output_elements, stream_pointer);
}

extern "C" int pi05_vision_trt_info(void* opaque, Pi05VisionTrtInfo* output, size_t output_bytes) {
    auto* handle = static_cast<Handle*>(opaque);
    if (Guard(handle))
        return 1;
    if (handle->prefix)
        return Fail(handle, "PI0.5 TRT handle kind differs");
    if (output == nullptr || output_bytes != sizeof(*output))
        return Fail(handle, "PI0.5 vision TRT info buffer size differs");
    *output = Pi05VisionTrtInfo{};
    output->abi_version = 1;
    output->compiled_trt_major = NV_TENSORRT_MAJOR;
    output->compiled_trt_minor = NV_TENSORRT_MINOR;
    output->compiled_trt_patch = NV_TENSORRT_PATCH;
    output->runtime_trt_version = getInferLibVersion();
    output->device_memory_bytes = handle->device_memory_bytes;
    output->input_elements = PI05_VISION_TRT_INPUT_ELEMENTS;
    output->output_elements = PI05_VISION_TRT_OUTPUT_ELEMENTS;
    std::snprintf(output->input_name, sizeof(output->input_name), "%s", handle->input_name.c_str());
    std::snprintf(output->output_name, sizeof(output->output_name), "%s",
                  handle->output_name.c_str());
    return 0;
}

extern "C" int pi05_prefix_trt_info(void* opaque, Pi05PrefixTrtInfo* output, size_t output_bytes) {
    auto* handle = static_cast<Handle*>(opaque);
    if (Guard(handle))
        return 1;
    if (!handle->prefix)
        return Fail(handle, "PI0.5 TRT handle kind differs");
    if (output == nullptr || output_bytes != sizeof(*output))
        return Fail(handle, "PI0.5 Prefix TRT info buffer size differs");
    *output = Pi05PrefixTrtInfo{};
    output->abi_version = 1;
    output->compiled_trt_major = NV_TENSORRT_MAJOR;
    output->compiled_trt_minor = NV_TENSORRT_MINOR;
    output->compiled_trt_patch = NV_TENSORRT_PATCH;
    output->runtime_trt_version = getInferLibVersion();
    output->device_memory_bytes = handle->device_memory_bytes;
    output->rows = handle->rows;
    output->input_elements = handle->input_elements;
    output->output_elements = handle->output_elements;
    std::snprintf(output->input_name, sizeof(output->input_name), "%s", handle->input_name.c_str());
    std::snprintf(output->output_name, sizeof(output->output_name), "%s",
                  handle->output_name.c_str());
    return 0;
}

extern "C" int pi05_vision_trt_destroy(void* opaque) {
    auto* handle = static_cast<Handle*>(opaque);
    if (handle == nullptr)
        return 0;
    if (handle->owner != std::this_thread::get_id())
        return Fail(handle, "PI0.5 vision TRT destroy called by a non-owner thread");
    int prior_device = -1;
    auto status = cudaGetDevice(&prior_device);
    if (status != cudaSuccess)
        return Fail(handle, CudaError("cudaGetDevice", status));
    status = cudaSetDevice(handle->device);
    if (status != cudaSuccess)
        return Fail(handle, CudaError("cudaSetDevice", status));
    std::string error;
    if (handle->stream_dirty) {
        status = cudaStreamSynchronize(handle->last_stream);
        if (status != cudaSuccess)
            error = CudaError("cudaStreamSynchronize TRT destroy", status);
    }
    Release(handle);
    const auto restore = cudaSetDevice(prior_device);
    if (error.empty() && restore != cudaSuccess)
        error = CudaError("cudaSetDevice restore", restore);
    if (!error.empty())
        return Fail(nullptr, error);
    g_error.clear();
    return 0;
}

extern "C" const char* pi05_vision_trt_last_error(void* opaque) {
    auto* handle = static_cast<Handle*>(opaque);
    return handle == nullptr ? g_error.c_str() : handle->error.c_str();
}

extern "C" int pi05_prefix_trt_destroy(void* opaque) {
    return pi05_vision_trt_destroy(opaque);
}

extern "C" const char* pi05_prefix_trt_last_error(void* opaque) {
    return pi05_vision_trt_last_error(opaque);
}

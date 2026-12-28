#include "dm05_tensorrt.h"

#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <utility>

namespace dm05 {
namespace {

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

std::vector<std::int64_t> ConvertDims(const nvinfer1::Dims& dims) {
    std::vector<std::int64_t> result;
    if (dims.nbDims < 0) {
        return result;
    }
    result.reserve(dims.nbDims);
    for (int index = 0; index < dims.nbDims; ++index) {
        result.push_back(dims.d[index]);
    }
    return result;
}

bool ConvertDims(const std::vector<std::int64_t>& source, nvinfer1::Dims* target,
                 std::string* error) {
    if (source.size() > nvinfer1::Dims::MAX_DIMS) {
        SetError(error, "TensorRT shape rank exceeds Dims::MAX_DIMS");
        return false;
    }
    target->nbDims = static_cast<int>(source.size());
    for (std::size_t index = 0; index < source.size(); ++index) {
        if (source[index] <= 0 || source[index] > std::numeric_limits<std::int32_t>::max()) {
            SetError(error, "TensorRT shape contains an invalid dimension");
            return false;
        }
        target->d[index] = static_cast<std::int32_t>(source[index]);
    }
    return true;
}

} // namespace

class TensorRtEngine::Logger final : public nvinfer1::ILogger {
  public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity > Severity::kWARNING) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        last_message_ = message == nullptr ? "TensorRT error" : message;
    }

    std::string last_message() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_message_;
    }

  private:
    mutable std::mutex mutex_;
    std::string last_message_;
};

std::unique_ptr<TensorRtEngine> TensorRtEngine::Open(const std::string& path, std::string* error) {
    auto value = std::unique_ptr<TensorRtEngine>(new TensorRtEngine());
    if (!value->Initialize(path, error)) {
        return nullptr;
    }
    return value;
}

TensorRtEngine::~TensorRtEngine() {
    for (auto* context : contexts_) {
        delete context;
    }
    delete engine_;
    delete runtime_;
}

bool TensorRtEngine::Initialize(const std::string& path, std::string* error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        SetError(error, "cannot open TensorRT engine: " + path);
        return false;
    }
    const std::streamsize size = stream.tellg();
    if (size <= 0) {
        SetError(error, "TensorRT engine is empty: " + path);
        return false;
    }
    stream.seekg(0);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    if (!stream.read(bytes.data(), size)) {
        SetError(error, "cannot read TensorRT engine: " + path);
        return false;
    }

    logger_ = std::make_unique<Logger>();
    runtime_ = nvinfer1::createInferRuntime(*logger_);
    if (runtime_ == nullptr) {
        SetError(error, "cannot create TensorRT runtime: " + logger_->last_message());
        return false;
    }
    engine_ = runtime_->deserializeCudaEngine(bytes.data(), bytes.size());
    if (engine_ == nullptr) {
        SetError(error, "cannot deserialize TensorRT engine: " + logger_->last_message());
        return false;
    }
    context_ = engine_->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
    if (context_ == nullptr) {
        SetError(error, "cannot create TensorRT execution context: " + logger_->last_message());
        return false;
    }
    contexts_.push_back(context_);
    context_memory_assigned_.push_back(false);
    const std::int64_t memory = engine_->getDeviceMemorySizeV2();
    if (memory < 0 ||
        static_cast<std::uint64_t>(memory) > std::numeric_limits<std::size_t>::max()) {
        SetError(error, "TensorRT engine reports invalid device-memory size");
        return false;
    }
    device_memory_bytes_ = static_cast<std::size_t>(memory);

    const int count = engine_->getNbIOTensors();
    if (count <= 0) {
        SetError(error, "TensorRT engine has no I/O tensors");
        return false;
    }
    tensors_.reserve(count);
    for (int index = 0; index < count; ++index) {
        const char* name = engine_->getIOTensorName(index);
        if (name == nullptr) {
            SetError(error, "TensorRT engine has an unnamed I/O tensor");
            return false;
        }
        tensors_.push_back(TensorRtTensor{
            .name = name,
            .mode = engine_->getTensorIOMode(name),
            .dtype = engine_->getTensorDataType(name),
            .engine_shape = ConvertDims(engine_->getTensorShape(name)),
        });
    }
    return true;
}

bool TensorRtEngine::CreateProfileContext(std::string* error) {
    auto* context = engine_->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
    if (context == nullptr) {
        SetError(error, "cannot create independent TensorRT profile context");
        return false;
    }
    contexts_.push_back(context);
    context_memory_assigned_.push_back(false);
    context_ = context;
    if (device_memory_ != nullptr &&
        !SetDeviceMemory(device_memory_, device_memory_bytes_, error)) {
        return false;
    }
    return true;
}

bool TensorRtEngine::SetDeviceMemory(void* memory, std::size_t bytes, std::string* error) {
    if ((device_memory_bytes_ > 0 && memory == nullptr) || bytes < device_memory_bytes_ ||
        bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        SetError(error, "TensorRT device-memory allocation is too small");
        return false;
    }
    context_->setDeviceMemoryV2(memory, static_cast<std::int64_t>(bytes));
    context_memory_assigned_[CurrentContextId()] = true;
    device_memory_ = memory;
    return true;
}

bool TensorRtEngine::SetInputShape(std::string_view name, const std::vector<std::int64_t>& shape,
                                   std::string* error) {
    nvinfer1::Dims dims{};
    if (!ConvertDims(shape, &dims, error)) {
        return false;
    }
    const std::string owned_name(name);
    if (!context_->setInputShape(owned_name.c_str(), dims)) {
        SetError(error, "TensorRT rejected input shape for " + owned_name + ": " +
                            logger_->last_message());
        return false;
    }
    return true;
}

std::vector<std::int64_t> TensorRtEngine::TensorShape(std::string_view name) const {
    const std::string owned_name(name);
    return ConvertDims(context_->getTensorShape(owned_name.c_str()));
}

bool TensorRtEngine::SetTensorAddress(std::string_view name, void* address, std::string* error) {
    const std::string owned_name(name);
    if (address == nullptr || !context_->setTensorAddress(owned_name.c_str(), address)) {
        SetError(error, "TensorRT rejected address for tensor " + owned_name);
        return false;
    }
    return true;
}

bool TensorRtEngine::Enqueue(cudaStream_t stream, std::string* error) {
    return EnqueueContext(CurrentContextId(), stream, error);
}

std::size_t TensorRtEngine::CurrentContextId() const {
    return contexts_.size() - 1U;
}

bool TensorRtEngine::EnqueueContext(std::size_t id, cudaStream_t stream, std::string* error) const {
    if (id >= contexts_.size()) {
        SetError(error, "TensorRT profile context ID is out of range");
        return false;
    }
    if (device_memory_bytes_ > 0 && !context_memory_assigned_[id]) {
        SetError(error, "TensorRT device memory has not been assigned");
        return false;
    }
    if (!contexts_[id]->enqueueV3(stream)) {
        SetError(error, "TensorRT enqueueV3 failed: " + logger_->last_message());
        return false;
    }
    return true;
}

std::size_t TensorRtDataTypeBytes(nvinfer1::DataType dtype) {
    switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
        return 4;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
        return 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kFP8:
        return 1;
    case nvinfer1::DataType::kINT64:
        return 8;
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kFP4:
    case nvinfer1::DataType::kINT4:
        return 0;
    default:
        return 0; // New TensorRT types are unsupported until explicitly handled.
    }
}

} // namespace dm05

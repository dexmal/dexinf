#ifndef DM05_FASTINFER_TENSORRT_H_
#define DM05_FASTINFER_TENSORRT_H_

#include <cuda_runtime_api.h>

#include <NvInfer.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dm05 {

struct TensorRtTensor {
    std::string name;
    nvinfer1::TensorIOMode mode;
    nvinfer1::DataType dtype;
    std::vector<std::int64_t> engine_shape;
};

class TensorRtEngine {
  public:
    static std::unique_ptr<TensorRtEngine> Open(const std::string& path, std::string* error);

    ~TensorRtEngine();
    TensorRtEngine(const TensorRtEngine&) = delete;
    TensorRtEngine& operator=(const TensorRtEngine&) = delete;

    const std::vector<TensorRtTensor>& tensors() const {
        return tensors_;
    }
    std::size_t device_memory_bytes() const {
        return device_memory_bytes_;
    }

    bool SetDeviceMemory(void* memory, std::size_t bytes, std::string* error);
    // Allocate a context for another captured profile. Existing contexts remain
    // alive and their shape/address bindings are never changed after capture.
    bool CreateProfileContext(std::string* error);
    // IDs remain stable for the engine lifetime. Enqueueing a saved context
    // leaves the current setup context and all shape/address bindings intact.
    // Contexts sharing device memory must execute serially on the model stream.
    std::size_t CurrentContextId() const;
    bool EnqueueContext(std::size_t id, cudaStream_t stream, std::string* error) const;
    bool SetInputShape(std::string_view name, const std::vector<std::int64_t>& shape,
                       std::string* error);
    std::vector<std::int64_t> TensorShape(std::string_view name) const;
    bool SetTensorAddress(std::string_view name, void* address, std::string* error);
    bool Enqueue(cudaStream_t stream, std::string* error);

  private:
    class Logger;
    TensorRtEngine() = default;
    bool Initialize(const std::string& path, std::string* error);

    std::unique_ptr<Logger> logger_;
    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;
    std::vector<nvinfer1::IExecutionContext*> contexts_;
    std::vector<bool> context_memory_assigned_;
    std::vector<TensorRtTensor> tensors_;
    std::size_t device_memory_bytes_ = 0;
    void* device_memory_ = nullptr;
};

std::size_t TensorRtDataTypeBytes(nvinfer1::DataType dtype);

} // namespace dm05

#endif // DM05_FASTINFER_TENSORRT_H_

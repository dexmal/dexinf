#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
#include "dm05_action_input_bias_linked.h"
#include "dm05_action_snapflow_update_linked.h"
#include "dm05_time_add_linked.h"
}

namespace {

constexpr std::size_t kRows = 10;
constexpr std::size_t kActionDim = 32;
constexpr std::size_t kActionElements = kRows * kActionDim;
constexpr std::size_t kHidden = 1024;
constexpr std::size_t kTimeElements = kRows * kHidden;

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void CheckDriver(CUresult status, std::string_view operation) {
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(operation) + ": " +
                             (message == nullptr ? "CUDA driver error" : message));
}

class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCuda(cudaMalloc(&pointer_, bytes), "cudaMalloc");
    }
    ~DeviceBuffer() {
        static_cast<void>(cudaFree(pointer_));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* get() const {
        return pointer_;
    }
    CUdeviceptr driver() const {
        return reinterpret_cast<CUdeviceptr>(pointer_);
    }

  private:
    void* pointer_ = nullptr;
};

std::uint16_t FloatToBfloat16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

float Bfloat16ToFloat(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

void Upload(const std::vector<std::uint16_t>& host, DeviceBuffer& device, cudaStream_t stream,
            std::string_view label) {
    CheckCuda(cudaMemcpyAsync(device.get(), host.data(), host.size() * 2U, cudaMemcpyHostToDevice,
                              stream),
              label);
}

void ExpectExact(const DeviceBuffer& device, const std::vector<std::uint16_t>& expected,
                 std::string_view label) {
    std::vector<std::uint16_t> actual(expected.size());
    CheckCuda(cudaMemcpy(actual.data(), device.get(), actual.size() * 2U, cudaMemcpyDeviceToHost),
              "download kernel output");
    const auto mismatch =
        std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
    if (mismatch.first != actual.end()) {
        const auto index = static_cast<std::size_t>(mismatch.first - actual.begin());
        throw std::runtime_error(std::string(label) + " mismatch at " + std::to_string(index) +
                                 ": actual=" + std::to_string(Bfloat16ToFloat(*mismatch.first)) +
                                 ", expected=" + std::to_string(Bfloat16ToFloat(*mismatch.second)));
    }
    std::cout << label << ": exact BF16 parity passed\n";
}

void TestTargetOutputHasNoFinalSilu(cudaStream_t stream, CUstream driver_stream) {
    std::vector<std::uint16_t> linear(kTimeElements);
    std::vector<std::uint16_t> bias(kHidden);
    std::vector<std::uint16_t> expected(kTimeElements);
    for (std::size_t index = 0; index < kTimeElements; ++index) {
        const float input =
            Bfloat16ToFloat(FloatToBfloat16(static_cast<float>(index % 29U) * 0.25F - 3.0F));
        const float addend = Bfloat16ToFloat(
            FloatToBfloat16(static_cast<float>(index % kHidden % 13U) * 0.125F - 0.5F));
        linear[index] = FloatToBfloat16(input);
        bias[index % kHidden] = FloatToBfloat16(addend);
        expected[index] = FloatToBfloat16(input + addend);
    }
    DeviceBuffer linear_device(linear.size() * 2U);
    DeviceBuffer bias_device(bias.size() * 2U);
    DeviceBuffer output_device(expected.size() * 2U);
    Upload(linear, linear_device, stream, "upload target output linear");
    Upload(bias, bias_device, stream, "upload target output bias");
    CheckDriver(dm05_action_input_bias_default(driver_stream, linear_device.driver(),
                                               bias_device.driver(), output_device.driver()),
                "target-time output bias");
    CheckCuda(cudaStreamSynchronize(stream), "sync target-time output bias");
    ExpectExact(output_device, expected, "target-time output bias (no SiLU)");
}

void TestConditioningAdd(cudaStream_t stream, CUstream driver_stream) {
    std::vector<std::uint16_t> left(kTimeElements);
    std::vector<std::uint16_t> right(kTimeElements);
    std::vector<std::uint16_t> expected(kTimeElements);
    for (std::size_t index = 0; index < kTimeElements; ++index) {
        const float left_value =
            Bfloat16ToFloat(FloatToBfloat16(static_cast<float>(index % 31U) * 0.0625F - 0.75F));
        const float right_value =
            Bfloat16ToFloat(FloatToBfloat16(static_cast<float>(index % 17U) * -0.03125F + 0.5F));
        left[index] = FloatToBfloat16(left_value);
        right[index] = FloatToBfloat16(right_value);
        expected[index] = FloatToBfloat16(left_value + right_value);
    }
    DeviceBuffer left_device(left.size() * 2U);
    DeviceBuffer right_device(right.size() * 2U);
    DeviceBuffer output_device(expected.size() * 2U);
    Upload(left, left_device, stream, "upload current-time conditioning");
    Upload(right, right_device, stream, "upload target-time conditioning");
    CheckDriver(dm05_time_add_default(driver_stream, left_device.driver(), right_device.driver(),
                                      output_device.driver()),
                "current/target-time add");
    CheckCuda(cudaStreamSynchronize(stream), "sync conditioning add");
    ExpectExact(output_device, expected, "current/target-time BF16 add");
}

void TestSnapflowUpdate(cudaStream_t stream, CUstream driver_stream) {
    std::vector<std::uint16_t> linear(kActionElements);
    std::vector<std::uint16_t> bias(kActionDim);
    std::vector<std::uint16_t> current(kActionElements);
    std::vector<std::uint16_t> action_mask(kActionDim, FloatToBfloat16(1.0F));
    std::vector<std::uint16_t> expected(kActionElements);
    action_mask.back() = FloatToBfloat16(0.0F);
    for (std::size_t action = 0; action < kActionDim; ++action) {
        bias[action] = FloatToBfloat16(static_cast<float>(action % 5U) * 0.125F - 0.25F);
    }
    for (std::size_t index = 0; index < kActionElements; ++index) {
        float linear_value = static_cast<float>(index % 23U) - 11.0F;
        if (index % 67U == 0U) {
            linear_value = 100.0F;
        } else if (index % 71U == 0U) {
            linear_value = -100.0F;
        } else if (index % 73U == 0U) {
            linear_value = 19.9375F;
        }
        linear[index] = FloatToBfloat16(linear_value);
        current[index] =
            FloatToBfloat16(static_cast<float>(static_cast<int>(index % 19U) - 9) * 0.25F);
        const std::size_t action = index % kActionDim;
        const float velocity = Bfloat16ToFloat(
            FloatToBfloat16(Bfloat16ToFloat(linear[index]) + Bfloat16ToFloat(bias[action])));
        const float clipped = std::clamp(velocity, -20.0F, 20.0F);
        const float updated =
            (Bfloat16ToFloat(current[index]) - clipped) * Bfloat16ToFloat(action_mask[action]);
        expected[index] = FloatToBfloat16(updated);
    }
    DeviceBuffer linear_device(linear.size() * 2U);
    DeviceBuffer bias_device(bias.size() * 2U);
    DeviceBuffer current_device(current.size() * 2U);
    DeviceBuffer mask_device(action_mask.size() * 2U);
    DeviceBuffer output_device(expected.size() * 2U);
    Upload(linear, linear_device, stream, "upload linear velocity");
    Upload(bias, bias_device, stream, "upload velocity bias");
    Upload(current, current_device, stream, "upload current action");
    Upload(action_mask, mask_device, stream, "upload action mask");
    CheckDriver(dm05_action_snapflow_update_default(driver_stream, linear_device.driver(),
                                                    bias_device.driver(), current_device.driver(),
                                                    mask_device.driver(), output_device.driver()),
                "SnapFlow update");
    CheckCuda(cudaStreamSynchronize(stream), "sync SnapFlow update");
    ExpectExact(output_device, expected, "raw+bias BF16, clamp(+/-20), one-step update");
}

} // namespace

int main() {
    try {
        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        cudaStream_t stream = nullptr;
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        const CUstream driver_stream = reinterpret_cast<CUstream>(stream);
        load_dm05_action_input_bias();
        load_dm05_time_add();
        load_dm05_action_snapflow_update();
        TestTargetOutputHasNoFinalSilu(stream, driver_stream);
        TestConditioningAdd(stream, driver_stream);
        TestSnapflowUpdate(stream, driver_stream);
        unload_dm05_action_snapflow_update();
        unload_dm05_time_add();
        unload_dm05_action_input_bias();
        CheckCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

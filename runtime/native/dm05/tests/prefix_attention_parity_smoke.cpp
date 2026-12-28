#include "dm05_flex_block_metadata.h"
#include "dm05_kernels.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t kBucket = 704;
constexpr std::size_t kHeadDimension = 256;
constexpr std::size_t kQueryHeads = 8;
constexpr std::size_t kKeyValueHeads = 4;

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void CheckDriver(CUresult status, std::string_view operation) {
    if (status == CUDA_SUCCESS) {
        return;
    }
    const char* name = nullptr;
    const char* message = nullptr;
    static_cast<void>(cuGetErrorName(status, &name));
    static_cast<void>(cuGetErrorString(status, &message));
    throw std::runtime_error(std::string(operation) + ": " + (name == nullptr ? "unknown" : name) +
                             " (" + (message == nullptr ? "no message" : message) + ")");
}

template <typename T> std::vector<T> ReadFile(const std::string& path, std::size_t elements) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    const auto bytes = static_cast<std::size_t>(stream.tellg());
    if (bytes != elements * sizeof(T)) {
        throw std::runtime_error("unexpected byte length for " + path + ": " +
                                 std::to_string(bytes));
    }
    stream.seekg(0);
    std::vector<T> output(elements);
    stream.read(reinterpret_cast<char*>(output.data()), static_cast<std::streamsize>(bytes));
    if (!stream) {
        throw std::runtime_error("cannot read " + path);
    }
    return output;
}

class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
        CheckCuda(cudaMalloc(&pointer_, bytes_), "cudaMalloc");
    }
    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            static_cast<void>(cudaFree(pointer_));
        }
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
    std::size_t bytes_ = 0;
};

template <typename T> void Upload(const std::vector<T>& source, DeviceBuffer& destination) {
    CheckCuda(cudaMemcpy(destination.get(), source.data(), source.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              "upload parity input");
}

float Bfloat16ToFloat(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 7) {
            std::cerr << "usage: " << argv[0]
                      << " QUERY_BF16 KEY_BF16 VALUE_BF16 ATTENTION_MASK_I64 "
                         "TOKEN_TYPE_I64 EXPECTED_OUTPUT_BF16\n";
            return 2;
        }
        constexpr std::size_t query_elements = kQueryHeads * kBucket * kHeadDimension;
        constexpr std::size_t key_value_elements = kKeyValueHeads * kBucket * kHeadDimension;
        constexpr std::size_t output_elements = query_elements;

        const auto query = ReadFile<std::uint16_t>(argv[1], query_elements);
        const auto key = ReadFile<std::uint16_t>(argv[2], key_value_elements);
        const auto value = ReadFile<std::uint16_t>(argv[3], key_value_elements);
        const auto attention_mask = ReadFile<std::int64_t>(argv[4], kBucket);
        const auto token_type_i64 = ReadFile<std::int64_t>(argv[5], kBucket);
        const auto expected = ReadFile<std::uint16_t>(argv[6], output_elements);

        std::vector<std::int8_t> key_valid(kBucket, 0);
        std::vector<std::int8_t> token_type(kBucket, 0);
        std::vector<std::int32_t> image_group(kBucket, -1);
        std::vector<std::int64_t> token_type_kernel(kBucket, 0);
        std::vector<std::int64_t> image_group_kernel(kBucket, -1);
        std::int32_t group = -1;
        bool previous_image = false;
        for (std::size_t index = 0; index < kBucket; ++index) {
            key_valid[index] = attention_mask[index] != 0 ? 1 : 0;
            token_type[index] = static_cast<std::int8_t>(token_type_i64[index]);
            token_type_kernel[index] = token_type_i64[index];
            const bool image = token_type[index] == 1;
            if (image && !previous_image) {
                ++group;
            }
            image_group[index] = image ? group : -1;
            image_group_kernel[index] = image ? group : -1;
            previous_image = image;
        }
        const auto metadata =
            dm05::flex_attention::BuildBlockMetadata(kBucket, key_valid, token_type, image_group);
        const auto layout = dm05::flex_attention::MetadataLayout(kBucket);
        std::cout << "partial counts:";
        for (std::size_t block = 0; block < layout.query_blocks; ++block) {
            std::cout << ' ' << metadata[layout.partial_count_offset + block];
        }
        std::cout << "\nfull counts:";
        for (std::size_t block = 0; block < layout.query_blocks; ++block) {
            std::cout << ' ' << metadata[layout.full_count_offset + block];
        }
        std::cout << '\n';

        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        CheckCuda(cudaFree(nullptr), "initialize CUDA context");
        DeviceBuffer query_device(query.size() * sizeof(query[0]));
        DeviceBuffer key_device(key.size() * sizeof(key[0]));
        DeviceBuffer value_device(value.size() * sizeof(value[0]));
        DeviceBuffer lse_device(kQueryHeads * kBucket * sizeof(float));
        DeviceBuffer max_device(kQueryHeads * kBucket * sizeof(float));
        DeviceBuffer key_valid_device(key_valid.size() * sizeof(key_valid[0]));
        DeviceBuffer token_type_device(token_type_kernel.size() * sizeof(token_type_kernel[0]));
        DeviceBuffer image_group_device(image_group_kernel.size() * sizeof(image_group_kernel[0]));
        DeviceBuffer metadata_device(metadata.size() * sizeof(metadata[0]));
        DeviceBuffer query_offset_device(sizeof(std::int64_t));
        DeviceBuffer flex_output_device(output_elements * sizeof(std::uint16_t));
        DeviceBuffer output_device(output_elements * sizeof(std::uint16_t));
        Upload(query, query_device);
        Upload(key, key_device);
        Upload(value, value_device);
        Upload(key_valid, key_valid_device);
        Upload(token_type_kernel, token_type_device);
        Upload(image_group_kernel, image_group_device);
        Upload(metadata, metadata_device);
        const std::vector<std::int64_t> query_offset = {0};
        Upload(query_offset, query_offset_device);

        dm05::AcquireDm05Kernels(10);
        const auto* kernels = dm05::FindBucketKernels(kBucket, 10);
        if (kernels == nullptr || kernels->attention_sliding == nullptr ||
            kernels->attention_head_to_token == nullptr) {
            throw std::runtime_error("b704 exact attention backend is unavailable");
        }
        CheckDriver(
            kernels->attention_sliding(
                nullptr, query_device.driver(), key_device.driver(), value_device.driver(),
                lse_device.driver(), max_device.driver(),
                metadata_device.driver() + layout.partial_count_offset * sizeof(std::int32_t),
                metadata_device.driver() + layout.partial_index_offset * sizeof(std::int32_t),
                metadata_device.driver() + layout.full_count_offset * sizeof(std::int32_t),
                metadata_device.driver() + layout.full_index_offset * sizeof(std::int32_t),
                query_offset_device.driver(), token_type_device.driver(),
                image_group_device.driver(), key_valid_device.driver(),
                flex_output_device.driver()),
            "prefix attention parity launch");
        CheckDriver(kernels->attention_head_to_token(nullptr, flex_output_device.driver(),
                                                     output_device.driver()),
                    "prefix attention parity transpose");
        CheckCuda(cudaDeviceSynchronize(), "prefix attention parity synchronize");
        std::vector<std::uint16_t> actual(output_elements);
        CheckCuda(cudaMemcpy(actual.data(), output_device.get(), actual.size() * sizeof(actual[0]),
                             cudaMemcpyDeviceToHost),
                  "download prefix attention output");
        dm05::ReleaseDm05Kernels();
        // Exercise the process-wide module lifecycle once more in the same CUDA
        // context.  A stale cached CUfunction after Release would fail here.
        dm05::AcquireDm05Kernels(10);
        const auto* reloaded = dm05::FindBucketKernels(kBucket, 10);
        if (reloaded == nullptr || reloaded->attention_sliding == nullptr) {
            throw std::runtime_error("b704 exact attention reload failed");
        }
        dm05::ReleaseDm05Kernels();
        std::cout << "exact attention module reload: ok\n";

        std::size_t mismatches = 0;
        float max_absolute = 0.0F;
        double total_absolute = 0.0;
        for (std::size_t index = 0; index < actual.size(); ++index) {
            if (actual[index] != expected[index]) {
                if (mismatches < 64U) {
                    const std::size_t dimension = index % kHeadDimension;
                    const std::size_t head = (index / kHeadDimension) % kQueryHeads;
                    const std::size_t token = index / (kHeadDimension * kQueryHeads);
                    std::cout << "mismatch token=" << token << ", head=" << head
                              << ", dim=" << dimension
                              << ", actual=" << Bfloat16ToFloat(actual[index])
                              << ", expected=" << Bfloat16ToFloat(expected[index]) << '\n';
                }
                ++mismatches;
            }
            const float actual_value = Bfloat16ToFloat(actual[index]);
            const float expected_value = Bfloat16ToFloat(expected[index]);
            if (!std::isfinite(actual_value) || !std::isfinite(expected_value)) {
                throw std::runtime_error("non-finite attention parity value");
            }
            const float error = std::abs(actual_value - expected_value);
            max_absolute = std::max(max_absolute, error);
            total_absolute += error;
        }
        std::cout << "attention parity: mismatches=" << mismatches << '/' << actual.size()
                  << ", max=" << max_absolute
                  << ", mean=" << total_absolute / static_cast<double>(actual.size()) << '\n';
        return mismatches == 0 ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

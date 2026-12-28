#include "dm05_public_attention.h"

#include <cuda_runtime_api.h>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void Check(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(code));
}
void Require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
struct Buffer {
    explicit Buffer(std::size_t bytes) {
        Check(cudaMalloc(&pointer, bytes));
    }
    ~Buffer() {
        static_cast<void>(cudaFree(pointer));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <typename T> T* as() {
        return static_cast<T*>(pointer);
    }
    void* pointer = nullptr;
};

void TestBucket(std::size_t bucket) {
    const std::size_t output_elements = bucket * 8 * 256;
    Buffer query(output_elements * 2), key(bucket * 4 * 256 * 2);
    Buffer value(bucket * 4 * 256 * 2), bias(bucket * bucket * 2);
    Buffer output(output_elements * 2);
    Buffer accumulation(dm05::PublicPrefixAttentionAccumulationBytes(bucket));
    Buffer valid_device(bucket), types_device(bucket), groups_device(bucket * 4);
    std::vector<std::int8_t> valid(bucket, 1), types(bucket, 0);
    std::vector<std::int32_t> groups(bucket, -1);
    for (std::size_t i = 0; i < 3; ++i)
        valid[i] = 0;
    for (std::size_t i = bucket - 17; i < bucket; ++i)
        valid[i] = 0;
    for (std::size_t i = 10; i < 30; ++i) {
        types.at(i) = 1;
        groups.at(i) = 0;
    }
    const std::uint16_t constants[] = {0x3F80, 0x4000, 0x4080, 0x4100};
    std::vector<std::uint16_t> values(bucket * 4 * 256);
    for (std::size_t head = 0; head < 4; ++head) {
        for (std::size_t index = 0; index < bucket * 256; ++index)
            values[head * bucket * 256 + index] = constants[head];
    }
    cudaStream_t stream;
    Check(cudaStreamCreate(&stream));
    Check(cudaMemsetAsync(query.pointer, 0, output_elements * 2, stream));
    Check(cudaMemsetAsync(key.pointer, 0, values.size() * 2, stream));
    Check(cudaMemcpyAsync(value.pointer, values.data(), values.size() * 2, cudaMemcpyHostToDevice,
                          stream));
    Check(cudaMemcpyAsync(valid_device.pointer, valid.data(), bucket, cudaMemcpyHostToDevice,
                          stream));
    Check(cudaMemcpyAsync(types_device.pointer, types.data(), bucket, cudaMemcpyHostToDevice,
                          stream));
    Check(cudaMemcpyAsync(groups_device.pointer, groups.data(), bucket * 4, cudaMemcpyHostToDevice,
                          stream));
    const auto launch = [&](bool full) {
        Check(dm05::LaunchPublicPrefixAttentionBias(
            stream, bucket, valid_device.as<std::int8_t>(), types_device.as<std::int8_t>(),
            groups_device.as<std::int32_t>(), bias.as<std::uint16_t>(), full));
        Check(dm05::LaunchPublicPrefixAttention(
            stream, bucket, query.as<std::uint16_t>(), key.as<std::uint16_t>(),
            value.as<std::uint16_t>(), bias.as<std::uint16_t>(), output.as<std::uint16_t>(),
            accumulation.as<float>()));
    };
    std::vector<std::uint16_t> actual_bias(bucket * bucket), actual(output_elements);
    const auto check_output = [&](bool empty) {
        Check(cudaStreamSynchronize(stream));
        Check(
            cudaMemcpy(actual.data(), output.pointer, output_elements * 2, cudaMemcpyDeviceToHost));
        for (std::size_t token = 0; token < bucket; ++token) {
            for (std::size_t head = 0; head < 8; ++head) {
                const auto expected = empty || token < 3 ? 0 : constants[head / 2];
                for (std::size_t d = 0; d < 256; ++d) {
                    Require(
                        actual[(token * 8 + head) * 256 + d] == expected,
                        "GQA, padding or empty-row output differs from exact constant-value expectation");
                }
            }
        }
    };
    for (bool full : {false, true}) {
        launch(full);
        check_output(false);
        Check(cudaMemcpy(actual_bias.data(), bias.pointer, actual_bias.size() * 2,
                         cudaMemcpyDeviceToHost));
        for (std::size_t q = 0; q < bucket; ++q) {
            for (std::size_t k = 0; k < bucket; ++k) {
                const bool image = types[q] == 1 && types[k] == 1 && groups[q] == groups[k];
                const std::uint16_t expected = valid[k] != 0 && (q >= k || image) ? 0 : 0xFF80;
                Require(actual_bias[q * bucket + k] == expected,
                        "Full/sliding visibility mismatch");
            }
        }
    }
    Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch(false);
    cudaGraph_t graph;
    Check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable;
    Check(cudaGraphInstantiate(&executable, graph, 0));
    for (int replay = 0; replay < 3; ++replay) {
        Check(cudaGraphLaunch(executable, stream));
        check_output(false);
    }
    Check(cudaMemsetAsync(valid_device.pointer, 0, bucket, stream));
    Check(cudaGraphLaunch(executable, stream));
    check_output(true);
    Check(cudaGraphExecDestroy(executable));
    Check(cudaGraphDestroy(graph));
    Check(cudaStreamDestroy(stream));
}
} // namespace

int main() {
    try {
        Require(dm05::PublicPrefixAttentionAccumulationBytes(880) == 0,
                "Unsupported profile was accepted");
        Check(dm05::ConfigurePublicPrefixAttention());
        for (std::size_t bucket : {576, 704, 768, 896, 1024})
            TestBucket(bucket);
        std::cout
            << "Public attention: five buckets, exact GQA, masks, empty rows and Graph replay passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

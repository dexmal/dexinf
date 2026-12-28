#include "dm05_cublaslt.h"
#include "dm05_weight_pack.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t kLayers = 34;
constexpr std::size_t kHidden = 1024;
constexpr std::size_t kModulation = 3072;

void CheckCuda(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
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

  private:
    void* pointer_ = nullptr;
};

class CudaStream {
  public:
    CudaStream() {
        CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
    }
    ~CudaStream() {
        if (stream_ != nullptr) {
            static_cast<void>(cudaStreamDestroy(stream_));
        }
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() const {
        return stream_;
    }

  private:
    cudaStream_t stream_ = nullptr;
};

std::vector<std::uint16_t> ReadBf16(const std::string& path, std::size_t elements) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream || static_cast<std::size_t>(stream.tellg()) != elements * sizeof(std::uint16_t)) {
        throw std::runtime_error("invalid BF16 tensor: " + path);
    }
    stream.seekg(0);
    std::vector<std::uint16_t> output(elements);
    stream.read(reinterpret_cast<char*>(output.data()),
                static_cast<std::streamsize>(output.size() * sizeof(output.front())));
    if (!stream) {
        throw std::runtime_error("cannot read BF16 tensor: " + path);
    }
    return output;
}

const dm05::PackedTensorView& RequireTensor(const dm05::WeightPack& pack, const std::string& name,
                                            std::span<const std::uint64_t> shape) {
    const auto* tensor = pack.Find(name);
    if (tensor == nullptr || tensor->dtype != dm05::PackedDtype::kBf16 ||
        !std::equal(tensor->shape.begin(), tensor->shape.end(), shape.begin(), shape.end())) {
        throw std::runtime_error("invalid packed tensor: " + name);
    }
    return *tensor;
}

float Bf16ToFloat(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

struct ParityStats {
    std::size_t elements = 0;
    std::size_t mismatches = 0;
    float maximum = 0.0F;
    double total = 0.0;

    void Add(std::span<const std::uint16_t> actual, std::span<const std::uint16_t> expected) {
        if (actual.size() != expected.size()) {
            throw std::runtime_error("parity tensor size mismatch");
        }
        for (std::size_t index = 0; index < actual.size(); ++index) {
            const float difference =
                std::abs(Bf16ToFloat(actual[index]) - Bf16ToFloat(expected[index]));
            maximum = std::max(maximum, difference);
            total += difference;
            mismatches += static_cast<std::size_t>(actual[index] != expected[index]);
        }
        elements += actual.size();
    }

    void Print(std::string_view label) const {
        std::cout << label << ": max=" << maximum
                  << ", mean=" << total / static_cast<double>(elements)
                  << ", mismatches=" << mismatches << '/' << elements << '\n';
    }
};

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "usage: " << argv[0]
                      << " WEIGHT_PACK ADARMS_COND_BF16 PYTHON_GOLDEN_DIR\n";
            return 2;
        }
        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        CudaStream stream;

        std::string error;
        auto pack = dm05::WeightPack::Open(argv[1], &error);
        if (pack == nullptr) {
            throw std::runtime_error(error);
        }
        const auto input = ReadBf16(argv[2], kHidden);
        const std::string golden = argv[3];
        const auto expected_input =
            ReadBf16(golden + "/input_modulations.bf16", kLayers * kModulation);
        const auto expected_mlp = ReadBf16(golden + "/mlp_modulations.bf16", kLayers * kModulation);
        const auto expected_final = ReadBf16(golden + "/final_modulation.bf16", kModulation);

        DeviceBuffer device_input(kHidden * sizeof(std::uint16_t));
        DeviceBuffer device_weight(kHidden * kModulation * sizeof(std::uint16_t));
        DeviceBuffer device_bias(kModulation * sizeof(std::uint16_t));
        DeviceBuffer device_output(kModulation * sizeof(std::uint16_t));
        CheckCuda(cudaMemcpyAsync(device_input.get(), input.data(),
                                  input.size() * sizeof(input.front()), cudaMemcpyHostToDevice,
                                  stream.get()),
                  "upload AdaRMS conditioning");

        auto context = dm05::CublasLtContext::Create(64ULL << 20U, &error);
        auto plan = context == nullptr
                        ? nullptr
                        : dm05::Bf16GemmPlan::CreateWithBias(*context, 1, kModulation, kHidden,
                                                             device_bias.get(), &error);
        if (plan == nullptr) {
            throw std::runtime_error(error);
        }

        const std::uint64_t weight_shape[] = {kHidden, kModulation};
        const std::uint64_t bias_shape[] = {kModulation};
        std::vector<std::uint16_t> actual(kModulation);
        ParityStats input_stats;
        ParityStats mlp_stats;
        ParityStats final_stats;
        auto run_head = [&](const std::string& name, std::span<const std::uint16_t> expected,
                            ParityStats* stats) {
            const auto& weight = RequireTensor(*pack, name + ".weight", weight_shape);
            const auto& bias = RequireTensor(*pack, name + ".bias", bias_shape);
            CheckCuda(cudaMemcpyAsync(device_weight.get(), weight.data, weight.bytes,
                                      cudaMemcpyHostToDevice, stream.get()),
                      "upload modulation weight");
            CheckCuda(cudaMemcpyAsync(device_bias.get(), bias.data, bias.bytes,
                                      cudaMemcpyHostToDevice, stream.get()),
                      "upload modulation bias");
            if (!plan->Run(*context, device_input.get(), device_weight.get(), device_output.get(),
                           stream.get(), &error)) {
                throw std::runtime_error(error);
            }
            CheckCuda(cudaMemcpyAsync(actual.data(), device_output.get(),
                                      actual.size() * sizeof(actual.front()),
                                      cudaMemcpyDeviceToHost, stream.get()),
                      "download modulation output");
            CheckCuda(cudaStreamSynchronize(stream.get()), "synchronize modulation head");
            stats->Add(actual, expected);
        };

        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const std::size_t offset = layer * kModulation;
            run_head("action.modulation.input." + std::to_string(layer),
                     std::span(expected_input).subspan(offset, kModulation), &input_stats);
            run_head("action.modulation.mlp." + std::to_string(layer),
                     std::span(expected_mlp).subspan(offset, kModulation), &mlp_stats);
        }
        run_head("action.modulation.final", expected_final, &final_stats);

        input_stats.Print("SnapFlow input modulation parity");
        mlp_stats.Print("SnapFlow MLP modulation parity");
        final_stats.Print("SnapFlow final modulation parity");
        if (input_stats.mismatches != 0 || mlp_stats.mismatches != 0 ||
            final_stats.mismatches != 0) {
            throw std::runtime_error("SnapFlow fused-bias modulation is not bitwise exact");
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

#include "dm05_tensorrt.h"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kHidden = 2560;
constexpr std::size_t kGuard = 128; // Preserve 256-byte tensor alignment.
constexpr std::uint16_t kSentinel = 0xa5a5;
constexpr std::array<std::size_t, 5> kBuckets{576, 704, 768, 896, 1024};

void Require(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}
void Cuda(cudaError_t status, const char* operation) {
    Require(status == cudaSuccess, std::string(operation) + ": " + cudaGetErrorString(status));
}

class Buffer {
  public:
    explicit Buffer(std::size_t bytes) : bytes_(bytes) {
        if (bytes)
            Cuda(cudaMalloc(&value_, bytes), "allocate");
    }
    ~Buffer() {
        if (value_)
            cudaFree(value_);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* get() const {
        return value_;
    }
    std::size_t bytes() const {
        return bytes_;
    }

  private:
    void* value_ = nullptr;
    std::size_t bytes_;
};

struct Stream {
    cudaStream_t value = nullptr;
    Stream() {
        Cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream");
    }
    ~Stream() {
        cudaStreamSynchronize(value);
        cudaStreamDestroy(value);
    }
};

struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
    }
};

struct Profile {
    explicit Profile(std::size_t rows)
        : bucket(rows), input((rows * kHidden + 2 * kGuard) * 2),
          output((rows * kHidden + 2 * kGuard) * 2) {}
    std::size_t bucket;
    Buffer input, output;
    std::vector<std::uint16_t> host_input, expected;
    std::unique_ptr<Graph> graph;
    std::uint16_t* in() const {
        return static_cast<std::uint16_t*>(input.get()) + kGuard;
    }
    std::uint16_t* out() const {
        return static_cast<std::uint16_t*>(output.get()) + kGuard;
    }
};

std::uint16_t Half(float value) {
    const __half half = __float2half_rn(value);
    std::uint16_t bits;
    std::memcpy(&bits, &half, 2);
    return bits;
}

std::vector<std::uint16_t> Download(const Buffer& buffer, cudaStream_t stream) {
    std::vector<std::uint16_t> result(buffer.bytes() / 2);
    Cuda(cudaMemcpyAsync(result.data(), buffer.get(), buffer.bytes(), cudaMemcpyDeviceToHost,
                         stream),
         "download");
    Cuda(cudaStreamSynchronize(stream), "synchronize download");
    return result;
}

void FillOutput(Profile& p, cudaStream_t stream) {
    Cuda(cudaMemsetAsync(p.output.get(), 0xa5, p.output.bytes(), stream), "sentinel output");
}

void Upload(Profile& p, unsigned variant, cudaStream_t stream) {
    p.host_input.assign(p.bucket * kHidden + 2 * kGuard, kSentinel);
    for (std::size_t i = 0; i < p.bucket * kHidden; ++i) {
        const int value = static_cast<int>((i * 37 + p.bucket * 11 + variant * 97) % 509) - 254;
        p.host_input[kGuard + i] = Half(static_cast<float>(value) / (variant ? 96.0F : 128.0F));
    }
    Cuda(cudaMemcpyAsync(p.input.get(), p.host_input.data(), p.input.bytes(),
                         cudaMemcpyHostToDevice, stream),
         "upload input");
}

void CheckGuards(const std::vector<std::uint16_t>& data) {
    for (std::size_t i = 0; i < kGuard; ++i) {
        Require(data[i] == kSentinel && data[data.size() - 1 - i] == kSentinel,
                "tensor guard overwritten");
    }
}

void CheckResult(Profile& p, cudaStream_t stream) {
    const auto result = Download(p.output, stream);
    CheckGuards(result);
    Require(p.expected.size() == p.bucket * kHidden, "missing reference output");
    for (std::size_t i = 0; i < p.expected.size(); ++i) {
        Require(result[kGuard + i] == p.expected[i], "FP16 bit mismatch at bucket " +
                                                         std::to_string(p.bucket) + ", element " +
                                                         std::to_string(i));
    }
    Require(Download(p.input, stream) == p.host_input, "input or input guard modified");
}

void Configure(dm05::TensorRtEngine& engine, Profile& p, std::string& error) {
    Require(engine.SetInputShape("hidden_states", {1, static_cast<std::int64_t>(p.bucket), kHidden},
                                 &error),
            error);
    Require(engine.TensorShape("layer_out") ==
                std::vector<std::int64_t>({1, static_cast<std::int64_t>(p.bucket), kHidden}),
            "output shape mismatch");
    Require(engine.SetTensorAddress("hidden_states", p.in(), &error), error);
    Require(engine.SetTensorAddress("layer_out", p.out(), &error), error);
}

void Reference(const std::string& path, Profile& p, cudaStream_t stream) {
    // A fresh engine containing only one context rules out saved-ID selection
    // or cross-profile address binding as the source of the expected result.
    std::unique_ptr<Buffer> memory;
    std::string error;
    auto engine = dm05::TensorRtEngine::Open(path, &error);
    Require(engine != nullptr, error);
    memory = std::make_unique<Buffer>(engine->device_memory_bytes());
    Require(engine->SetDeviceMemory(memory->get(), memory->bytes(), &error), error);
    Configure(*engine, p, error);
    FillOutput(p, stream);
    Require(engine->Enqueue(stream, &error), error);
    auto result = Download(p.output, stream);
    CheckGuards(result);
    p.expected.assign(result.begin() + kGuard, result.end() - kGuard);
    for (auto bits : p.expected) {
        __half value;
        std::memcpy(&value, &bits, 2);
        Require(std::isfinite(__half2float(value)), "non-finite single-context reference");
    }
}

void CheckCurrent(const dm05::TensorRtEngine& engine, std::size_t id, std::size_t bucket) {
    Require(engine.CurrentContextId() == id, "saved-ID enqueue changed the current context");
    const std::vector<std::int64_t> shape{1, static_cast<std::int64_t>(bucket), kHidden};
    Require(engine.TensorShape("hidden_states") == shape &&
                engine.TensorShape("layer_out") == shape,
            "saved-ID enqueue changed current-context shapes");
}

void UnassignedContext(const std::string& path, cudaStream_t stream, std::size_t old_bucket,
                       std::size_t latest_bucket) {
    Profile old(old_bucket), latest(latest_bucket);
    Upload(old, 0, stream);
    Upload(latest, 0, stream);
    std::unique_ptr<Buffer> memory;
    std::string error;
    auto engine = dm05::TensorRtEngine::Open(path, &error);
    Require(engine != nullptr && engine->device_memory_bytes() > 0,
            "test requires nonzero TRT workspace");
    Configure(*engine, old, error);
    Require(engine->CurrentContextId() == 0, "initial context ID must be zero");
    Require(engine->CreateProfileContext(&error), error);
    Configure(*engine, latest, error);
    memory = std::make_unique<Buffer>(engine->device_memory_bytes());
    Require(engine->SetDeviceMemory(memory->get(), memory->bytes(), &error), error);
    FillOutput(old, stream);
    FillOutput(latest, stream);
    Require(!engine->EnqueueContext(0, stream, &error) &&
                error.find("memory has not been assigned") != std::string::npos,
            "old unassigned context accepted another context's workspace flag");
    Require(!engine->EnqueueContext(2, stream, &error), "invalid context ID was accepted");
    Require(!engine->EnqueueContext(std::numeric_limits<std::size_t>::max(), stream, &error),
            "overflow context ID was accepted");
    for (const auto* p : {&old, &latest}) {
        const auto values = Download(p->output, stream);
        Require(std::all_of(values.begin(), values.end(), [](auto x) { return x == kSentinel; }),
                "rejected context wrote output");
    }
    Require(
        engine->CurrentContextId() == 1 &&
            engine->TensorShape("hidden_states") ==
                std::vector<std::int64_t>({1, static_cast<std::int64_t>(latest_bucket), kHidden}),
        "rejection changed current setup context");
    Require(engine->EnqueueContext(1, stream, &error), error);
    Cuda(cudaStreamSynchronize(stream), "latest assigned context");
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: dm05_tensorrt_context_smoke PREFIX_FP8_ENGINE [BUCKET ...]\n";
        return 2;
    }
    try {
        std::vector<std::size_t> buckets(kBuckets.begin(), kBuckets.end());
        if (argc > 2) {
            buckets.clear();
            for (int i = 2; i < argc; ++i) {
                const auto value = std::stoull(argv[i]);
                Require(std::find(kBuckets.begin(), kBuckets.end(), value) != kBuckets.end(),
                        "unknown test bucket");
                buckets.push_back(value);
            }
            Require(buckets.size() >= 2 && std::is_sorted(buckets.begin(), buckets.end()) &&
                        std::adjacent_find(buckets.begin(), buckets.end()) == buckets.end(),
                    "test needs at least two distinct ascending buckets");
        }
        Stream stream;
        UnassignedContext(argv[1], stream.value, buckets[0], buckets[1]);
        std::unique_ptr<Buffer> memory;
        std::string error;
        auto engine = dm05::TensorRtEngine::Open(argv[1], &error);
        Require(engine != nullptr, error);
        std::vector<std::unique_ptr<Profile>> profiles;
        for (auto bucket : buckets)
            profiles.push_back(std::make_unique<Profile>(bucket));
        Require(engine->tensors().size() == 2, "expected exactly input/output tensors");
        for (const auto& t : engine->tensors())
            Require(t.dtype == nvinfer1::DataType::kHALF, "expected FP16 engine I/O");
        memory = std::make_unique<Buffer>(engine->device_memory_bytes());
        Require(engine->SetDeviceMemory(memory->get(), memory->bytes(), &error), error);
        // Create and bind ALL contexts before executing any of the saved IDs.
        for (std::size_t i = 0; i < profiles.size(); ++i) {
            if (i)
                Require(engine->CreateProfileContext(&error), error);
            Require(engine->CurrentContextId() == i, "context IDs are not stable creation indices");
            Configure(*engine, *profiles[i], error);
        }
        std::size_t compared = 0;
        for (unsigned variant = 0; variant < 2; ++variant) {
            for (auto& p : profiles) {
                Upload(*p, variant, stream.value);
                Reference(argv[1], *p, stream.value);
            }
            // Reverse A/B/A, including all adjacent pairs; then exercise Enqueue()
            // on the last setup context after saved-ID calls.
            for (std::size_t i = profiles.size(); i-- > 0;) {
                for (auto id : {i, (i + profiles.size() - 1) % profiles.size(), i}) {
                    auto& p = *profiles[id];
                    FillOutput(p, stream.value);
                    Require(engine->EnqueueContext(id, stream.value, &error), error);
                    CheckResult(p, stream.value);
                    CheckCurrent(*engine, profiles.size() - 1, buckets.back());
                    compared += p.expected.size();
                }
            }
            FillOutput(*profiles.back(), stream.value);
            Require(engine->Enqueue(stream.value, &error), error);
            CheckResult(*profiles.back(), stream.value);
            CheckCurrent(*engine, profiles.size() - 1, buckets.back());
            for (std::size_t i = profiles.size(); i-- > 0;) {
                auto& p = *profiles[i];
                if (!p.graph) {
                    p.graph = std::make_unique<Graph>();
                    Cuda(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal),
                         "begin capture");
                    Require(engine->EnqueueContext(i, stream.value, &error), error);
                    Cuda(cudaStreamEndCapture(stream.value, &p.graph->graph), "end capture");
                    Cuda(cudaGraphInstantiate(&p.graph->exec, p.graph->graph, 0),
                         "instantiate graph");
                }
            }
            for (unsigned replay = 0; replay < 3; ++replay) {
                for (std::size_t i = profiles.size(); i-- > 0;) {
                    auto& p = *profiles[i];
                    FillOutput(p, stream.value);
                    Cuda(cudaGraphLaunch(p.graph->exec, stream.value), "replay graph");
                    CheckResult(p, stream.value);
                    CheckCurrent(*engine, profiles.size() - 1, buckets.back());
                    compared += p.expected.size();
                }
            }
            std::cout << "variant=" << variant << " contexts=" << profiles.size()
                      << ": reverse A/B/A + graph3 exact; current_id=" << profiles.size() - 1
                      << " shape=" << buckets.back() << '\n';
        }
        // All graphs must be destroyed before contexts, tensor buffers or shared workspace.
        for (auto& p : profiles)
            p->graph.reset();
        engine.reset();
        std::cout << "PASS compared_fp16_elements=" << compared
                  << " invalid_or_unassigned_rejections=3 bit_mismatches=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

#include "dm05_cublaslt.h"
#include "dm05_public_snapflow.h"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void Check(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(code));
}
struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(std::size_t bytes) {
        Check(cudaMalloc(&ptr, bytes));
    }
    ~Buffer() {
        cudaFree(ptr);
    }
};
template <typename T> std::vector<T> Read(const char* path, std::size_t count) {
    if (std::filesystem::file_size(path) != count * sizeof(T))
        throw std::runtime_error("input file size mismatch");
    std::vector<T> output(count);
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(output.data()), count * sizeof(T)))
        throw std::runtime_error("input read failed");
    return output;
}
template <typename T> void Write(const std::string& path, const std::vector<T>& data) {
    if (std::filesystem::exists(path))
        throw std::runtime_error("refusing to replace oracle output");
    std::ofstream stream(path, std::ios::binary);
    if (!stream.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T)))
        throw std::runtime_error("output write failed");
}
std::uint16_t Bf16(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}
float Fp32(std::uint16_t x) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(x) << 16U);
}
struct Projection {
    std::vector<float> fp32;
    std::vector<std::uint16_t> bf16;
};
Projection Project(std::size_t m, std::size_t n, std::size_t k,
                   const std::vector<std::uint16_t>& input,
                   const std::vector<std::uint16_t>& weight,
                   const std::vector<std::uint16_t>& bias) {
    Buffer x(input.size() * 2), w(weight.size() * 2), b(bias.size() * 2);
    Buffer xf(input.size() * 4), wf(weight.size() * 4), bf(bias.size() * 4);
    Buffer output(m * n * 4), rounded(m * n * 2);
    Check(cudaMemcpy(x.ptr, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(w.ptr, weight.data(), weight.size() * 2, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(b.ptr, bias.data(), bias.size() * 2, cudaMemcpyHostToDevice));
    cudaStream_t stream;
    Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Check(dm05::PublicBf16ToFp32(x.ptr, xf.ptr, input.size(), stream));
    Check(dm05::PublicProjectionWeightFp32(w.ptr, wf.ptr, k, n, stream));
    Check(dm05::PublicBf16ToFp32(b.ptr, bf.ptr, bias.size(), stream));
    std::string error;
    auto context = dm05::CublasLtContext::Create(64ULL << 20U, &error);
    if (!context)
        throw std::runtime_error(error);
    auto plan = dm05::Fp32GemmPlan::Create(*context, m, n, k, bf.ptr, &error);
    if (!plan)
        throw std::runtime_error(error);
    auto run = [&]() {
        if (!plan->Run(*context, xf.ptr, wf.ptr, output.ptr, stream, &error))
            throw std::runtime_error(error);
        Check(dm05::PublicFp32ToBf16(output.ptr, rounded.ptr, m * n, stream));
    };
    run();
    Check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    run();
    Check(cudaStreamEndCapture(stream, &graph));
    Check(cudaGraphInstantiate(&exec, graph, 0));
    for (int repeat = 0; repeat < 3; ++repeat)
        Check(cudaGraphLaunch(exec, stream));
    Check(cudaStreamSynchronize(stream));
    Projection result{std::vector<float>(m * n), std::vector<std::uint16_t>(m * n)};
    Check(cudaMemcpy(result.fp32.data(), output.ptr, m * n * 4, cudaMemcpyDeviceToHost));
    Check(cudaMemcpy(result.bf16.data(), rounded.ptr, m * n * 2, cudaMemcpyDeviceToHost));
    Check(cudaGraphExecDestroy(exec));
    Check(cudaGraphDestroy(graph));
    Check(cudaStreamDestroy(stream));
    return result;
}
std::vector<float> Update(const std::vector<float>& velocity,
                          const std::vector<std::uint16_t>& noise,
                          const std::vector<std::uint16_t>& mask) {
    Buffer v(velocity.size() * 4), x(noise.size() * 2), m(mask.size() * 2), y(velocity.size() * 4);
    Check(cudaMemcpy(v.ptr, velocity.data(), velocity.size() * 4, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(x.ptr, noise.data(), noise.size() * 2, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(m.ptr, mask.data(), mask.size() * 2, cudaMemcpyHostToDevice));
    Check(dm05::PublicSnapflowUpdateFp32(v.ptr, x.ptr, m.ptr, y.ptr, velocity.size(), mask.size(),
                                         20.0F, nullptr));
    std::vector<float> output(velocity.size());
    Check(cudaMemcpy(output.data(), y.ptr, output.size() * 4, cudaMemcpyDeviceToHost));
    return output;
}
void SelfTest() {
    const std::vector<std::uint16_t> x = {Bf16(1), Bf16(0.5F), Bf16(-2),
                                          Bf16(2), Bf16(-1),   Bf16(0.25F)};
    const std::vector<std::uint16_t> w = {Bf16(1), Bf16(0.5F), Bf16(0),    Bf16(1),
                                          Bf16(0), Bf16(2),    Bf16(-2),   Bf16(0),
                                          Bf16(0), Bf16(-1),   Bf16(0.5F), Bf16(0)};
    const std::vector<std::uint16_t> b = {Bf16(0.001F), Bf16(0.5F), Bf16(-0.001F), Bf16(0.25F)};
    const auto y = Project(2, 4, 3, x, w, b);
    for (std::size_t i = 0; i < 8; ++i) {
        float expected = 0;
        for (std::size_t j = 0; j < 3; ++j)
            expected += Fp32(x[(i / 4) * 3 + j]) * Fp32(w[j * 4 + i % 4]);
        expected += Fp32(b[i % 4]);
        if (y.fp32[i] != expected || y.bf16[i] != Bf16(expected))
            throw std::runtime_error("matrix/bias/BF16 cast mismatch");
    }
    if (y.fp32[0] == Fp32(Bf16(y.fp32[0])))
        throw std::runtime_error("projection was rounded to BF16");
    const std::vector<float> velocity = {1.001F, -21, 25,    std::numeric_limits<float>::infinity(),
                                         20,     -20, 0.25F, -0.5F};
    const std::vector<std::uint16_t> noise = {Bf16(1),  Bf16(2), Bf16(0), Bf16(0),
                                              Bf16(-1), Bf16(3), Bf16(0), Bf16(0)};
    const std::vector<std::uint16_t> mask = {Bf16(1), Bf16(1), Bf16(0), Bf16(0)};
    const auto actions = Update(velocity, noise, mask);
    for (std::size_t i = 0; i < actions.size(); ++i) {
        if (!std::isfinite(velocity[i])) {
            if (std::isfinite(actions[i]))
                throw std::runtime_error("masked nonfinite velocity hidden");
            continue;
        }
        const float m = Fp32(mask[i % 4]);
        const float expected = (Fp32(noise[i]) - std::clamp(velocity[i], -20.0F, 20.0F) * m) * m;
        if (actions[i] != expected)
            throw std::runtime_error("FP32 mask/clamp/update mismatch");
    }
    if (actions[0] == 0 || actions[0] == Fp32(Bf16(actions[0])))
        throw std::runtime_error("1.001 FP32 update lost precision");
    // Reduced from a real RoboTwin2 16k projection at [48,364]. A 64 MiB
    // heuristic selects a different split-K reduction and returns a value
    // below this exact midpoint, changing one BF16 bit and the later actions.
    // Keep the actual matrix dimensions so the old implementation reproduces
    // the failure; Project also checks three CUDA Graph replays.
    const std::uint16_t midpoint_input[] = {
        0xc00d, 0x400e, 0x3d5f, 0x3e24, 0x3f3a, 0x3e71, 0xbfa2, 0x3f09, 0x3f1a, 0xbfcd, 0xbfb9,
        0x3f88, 0x4050, 0x3e4f, 0x0000, 0x8000, 0x0000, 0x8000, 0x0000, 0x0000, 0x0000, 0x8000,
        0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x0000, 0x8000, 0x8000, 0x0000, 0x0000};
    const std::uint16_t midpoint_weight[] = {
        0xbc53, 0xbcdc, 0x3cac, 0x3c86, 0xbcb2, 0x3c93, 0x3c9e, 0xbc10, 0xbcdc, 0xbb8b, 0x3b84,
        0x3cd1, 0x3c71, 0xb841, 0x3d08, 0x3cdd, 0x3c4f, 0xbcfe, 0x3c94, 0x3d88, 0xbcc2, 0xbd58,
        0x3c93, 0x3c57, 0x3cd1, 0x3d16, 0x3cfc, 0xbc26, 0xbc57, 0x3c50, 0x3d28, 0x3cf8};
    std::vector<std::uint16_t> mx(50 * 32, 0), mw(32 * 1024, 0), mb(1024, 0);
    std::copy(std::begin(midpoint_input), std::end(midpoint_input), mx.begin() + 48 * 32);
    for (std::size_t j = 0; j < 32; ++j)
        mw[j * 1024 + 364] = midpoint_weight[j];
    mb[364] = 0x3b81;
    const auto midpoint = Project(50, 1024, 32, mx, mw, mb);
    if (midpoint.fp32[48 * 1024 + 364] != -0.0044708251953125F ||
        midpoint.bf16[48 * 1024 + 364] != 0xbb92U)
        throw std::runtime_error("public input projection BF16 midpoint regression");
    std::cout
        << "strict FP32 GEMM, bias, BF16 input cast, 3 graph replays, 1.001 update, mask/clamp/nonfinite: passed\n";
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            SelfTest();
            return 0;
        }
        if (argc != 8 && argc != 10)
            throw std::runtime_error(
                "usage: [M N K input.bf16 weight_transposed.bf16 bias.bf16 output_prefix [masked_noise.bf16 mask.bf16]]");
        const auto m = std::stoul(argv[1]), n = std::stoul(argv[2]), k = std::stoul(argv[3]);
        if (!m || !n || !k || m > 1024 || n > 4096 || k > 4096)
            throw std::runtime_error("invalid injection shape");
        auto result = Project(m, n, k, Read<std::uint16_t>(argv[4], m * k),
                              Read<std::uint16_t>(argv[5], k * n), Read<std::uint16_t>(argv[6], n));
        Write(std::string(argv[7]) + ".f32", result.fp32);
        Write(std::string(argv[7]) + ".bf16", result.bf16);
        if (argc == 10)
            Write(std::string(argv[7]) + ".actions.f32",
                  Update(result.fp32, Read<std::uint16_t>(argv[8], m * n),
                         Read<std::uint16_t>(argv[9], n)));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

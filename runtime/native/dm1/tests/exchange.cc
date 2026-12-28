#include "common.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <nccl.h>

#include <algorithm>
#include <numeric>
#include <future>

namespace dm1::vlm_cuda {
Tensor decode_normalize(Tensor&, const Tensor&, const Tensor&, bool);
Tensor exchange_normalize(Tensor&, const Tensor&, const Tensor&, const Rank&, Tensor&);
} // namespace dm1::vlm_cuda

using namespace dm1;

namespace {
void exercise(int index, ncclComm_t comm, const Exchange& exchange) {
    c10::InferenceMode inference;
    Rank base{index, 2, at::Device(at::kCUDA, index), comm};
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool(false, index));
    const auto opts = at::TensorOptions().device(base.device);
    Rank fast = base;
    Tensor rounds;
    exchange.bind(fast, rounds);
    auto epochs = at::full({8}, -3, opts.dtype(at::kInt));
    bool matched = true;
    for (int step = 0; step < 16; ++step) {
        // Odd prefill row counts leave one rank a shorter shard. Alternate
        // one- and two-stage collectives as the decode counter wraps.
        for (bool expert : {false, true}) {
            auto data = at::randn({expert ? 50 : 2479 + step, expert ? 2048 : 2560},
                                  opts.dtype(at::kBFloat16));
            data.add_(index * 0.25);
            auto expected = data.clone();
            base.reduce(expected, expert);
            fast.reduce(data, expert);
            matched &= expected.equal(data);
        }
        for (int rows : {1, 8, 4, 6, 2, 3}) {
            auto residual = at::randn({rows, 2560}, opts);
            auto reference = residual.clone();
            auto weight = at::ones({2560}, opts);
            auto delta = at::randn({rows, 2560}, opts.dtype(at::kBFloat16));
            delta.add_(index * 0.125);
            auto reduced = delta.clone();
            base.sum(reduced);
            auto expected = vlm_cuda::decode_normalize(reference, weight, reduced, true);
            auto output = vlm_cuda::exchange_normalize(residual, weight, delta, fast, epochs);
            matched &= residual.equal(reference) && output.equal(expected);
        }
    }
    TORCH_CHECK(matched, "mapped exchange differs from NCCL on rank ", index);
}
// Cover the same eager and graph paths on every supported GPU, including
// H100. Compute the expected reduction independently of NCCL on the host.
void replay(int index, int size, ncclComm_t comm, RankGate& gate, const Exchange& exchange) {
    c10::InferenceMode inference;
    Rank rank{index, size, at::Device(at::kCUDA, index), comm};
    rank.gate = &gate;
    auto stream = c10::cuda::getStreamFromPool(false, index);
    c10::cuda::CUDAStreamGuard guard(stream);
    auto opts = at::TensorOptions().device(rank.device);
    Rank fast = rank;
    Tensor rounds;
    exchange.bind(fast, rounds);
    auto epochs = at::zeros({fast.rows}, opts.dtype(at::kInt));
    for (int rows : {1, 8, 2, 6, 4, 3, 8}) {
        auto residual = at::zeros({rows, 2560}, opts);
        auto delta = at::zeros_like(residual, opts.dtype(at::kBFloat16));
        auto weight = at::ones({2560}, opts);
        auto prefill = at::zeros({2371 + rows, 2560}, opts.dtype(at::kBFloat16));
        auto expert = at::zeros({50, 2048}, opts.dtype(at::kBFloat16));
        auto run = [&] {
            fast.reduce(prefill, false);
            fast.reduce(expert, true);
            return vlm_cuda::exchange_normalize(residual, weight, delta, fast, epochs);
        };
        run();
        stream.synchronize();
        at::cuda::CUDAGraph graph;
        graph.capture_begin({}, cudaStreamCaptureModeThreadLocal);
        auto output = run();
        graph.capture_end();
        for (int repeat = 0; repeat < 3; ++repeat) {
            // The same fixed inputs on every rank, with a different shard
            // and residual on each replay to detect stale buffers.
            auto shards = at::arange(size * rows * 2560, at::kFloat)
                              .reshape({size, rows, 2560})
                              .add_(repeat * 127)
                              .mul_(0.123f)
                              .sin_()
                              .to(at::kBFloat16);
            auto expected = shards[0].to(at::kFloat);
            for (int r = 1; r < size; ++r)
                expected.add_(shards[r]);
            auto reduced = expected.to(rank.device, at::kBFloat16);
            residual.fill_(0.25 * repeat);
            delta.copy_(shards[index]);
            auto ref = residual.clone();
            auto normalized = vlm_cuda::decode_normalize(ref, weight, reduced, true);
            prefill.normal_(index * 0.25, 1.0);
            expert.normal_(index * 0.125, 1.0);
            auto prefill_ref = prefill.clone();
            auto expert_ref = expert.clone();
            rank.reduce(prefill_ref, false);
            rank.reduce(expert_ref, true);
            rank.arrive(RankGate::Op::Decode);
            graph.replay();
            TORCH_CHECK(prefill.equal(prefill_ref) && expert.equal(expert_ref), "wrong TP", size,
                        " INT8 exchange on rank ", index);
            TORCH_CHECK(residual.equal(ref) && output.equal(normalized), "wrong TP", size,
                        " graph reduction on rank ", index);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    C10_CUDA_CHECK(cudaGetDeviceCount(&devices));
    at::manual_seed(20261223);
    if (argc == 2) {
        const int size = std::stoi(argv[1]);
        TORCH_CHECK(size == 2 || size == 4 || size == 8, "invalid TP");
        if (devices < size)
            return 77;
        cudaDeviceProp props{};
        C10_CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
        std::vector<int> devices(size);
        std::iota(devices.begin(), devices.end(), 0);
        Exchange exchange(devices, 8, std::string(props.name).find("H100") != std::string::npos);
        RankGate gate(size);
        std::vector<ncclComm_t> comms(size);
        TORCH_CHECK(ncclCommInitAll(comms.data(), size, nullptr) == ncclSuccess,
                    "NCCL init failed");
        std::vector<std::future<void>> jobs;
        for (int i = 0; i < size; ++i)
            jobs.emplace_back(std::async(std::launch::async, replay, i, size, comms[i],
                                         std::ref(gate), std::cref(exchange)));
        for (auto& job : jobs)
            job.get();
        for (auto comm : comms)
            TORCH_CHECK(ncclCommDestroy(comm) == ncclSuccess, "NCCL destroy failed");
        return 0;
    }
    if (devices < 2)
        return 77;
    for (int device : {0, 1}) {
        cudaDeviceProp props{};
        C10_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
        if (std::string(props.name) != "NVIDIA GeForce RTX 4090")
            return 77;
    }
    ncclComm_t comms[2];
    TORCH_CHECK(ncclCommInitAll(comms, 2, nullptr) == ncclSuccess, "NCCL init failed");
    Exchange exchange({0, 1}, 8, false);
    auto peer = std::async(std::launch::async, exercise, 1, comms[1], std::cref(exchange));
    exercise(0, comms[0], exchange);
    peer.get();
    for (auto comm : comms)
        TORCH_CHECK(ncclCommDestroy(comm) == ncclSuccess, "NCCL destroy failed");
}

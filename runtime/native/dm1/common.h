#pragma once

#include "rank_gate.h"

#include <ATen/ATen.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dm1 {
using at::Tensor;

// The checkpoint is mapped once on the host. Rank loaders stage only their shards.
class Weights {
  public:
    explicit Weights(int fd);
    ~Weights();
    Tensor get(const std::string& full_safetensors_key) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct Rank {
    int index;
    int size;
    at::Device device;
    void* comm = nullptr;
    static constexpr uint64_t kPeerTimeoutCycles = 15000000000ULL;
    static constexpr int kPairs = 1280;
    static constexpr int kSlots = 2;

    // Non-owning, graph-stable views of the group's exchange. H100 stripes
    // use one backing per GPU. RTX ranks share a single mapped allocation.
    struct Views {
        unsigned char* base[8] = {};
        int tiles = 0;
    } transport;
    unsigned* rounds = nullptr;
    uint64_t* exchange = nullptr;
    uint64_t* multicast = nullptr;
    int rows = 0;

    RankGate* gate = nullptr;
    void arrive(RankGate::Op op, size_t count = 0) const {
        if (gate)
            gate->wait(op, count);
    }
    void sum(Tensor& tensor) const;
    void reduce(Tensor& tensor, bool expert) const;
    Tensor gather(const Tensor& local) const;
};

// One process owns all ranks. CUDA VMM can grant access to exactly these
// GPUs without IPC handles or process-wide peer-access settings.
class Exchange {
  public:
    Exchange(const std::vector<int>& devices, int rows, bool hopper);
    ~Exchange();
    void bind(Rank& rank, Tensor& rounds) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct KV {
    std::vector<Tensor> k;
    std::vector<Tensor> v;
};
} // namespace dm1

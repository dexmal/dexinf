#include "rank_gate.h"

#include <future>
#include <string>
#include <vector>

using dm1::RankGate;
using Op = RankGate::Op;

namespace {
void exercise(int size, int failure_at) {
    RankGate gate(size);
    std::vector<std::future<std::string>> jobs;
    for (int rank = 0; rank < size; ++rank)
        jobs.push_back(std::async(std::launch::async, [&, rank] {
            try {
                for (int round = 0; round < 32; ++round) {
                    if (rank == size - 1 && round == failure_at)
                        throw std::runtime_error("injected failure");
                    gate.wait(Op::Gather, round + 1);
                    gate.wait(Op::Step);
                }
                gate.wait(Op::Done);
                return std::string();
            } catch (const std::exception& e) {
                gate.cancel(std::current_exception());
                return std::string(e.what());
            }
        }));
    for (auto& job : jobs)
        if (job.get() != (failure_at < 0 ? "" : "injected failure"))
            throw std::runtime_error("rank failed to observe cancellation");
}
} // namespace

int main() {
    for (int size : {2, 4, 8})
        for (int round : {-1, 0, 13})
            exercise(size, round);
    RankGate gate(2);
    auto peer = std::async(std::launch::async, [&] { gate.wait(Op::Step); });
    try {
        gate.wait(Op::Done);
        return 1;
    } catch (const std::runtime_error&) {
    }
    try {
        peer.get();
        return 1;
    } catch (const std::runtime_error&) {
    }
}

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>

namespace dm1 {

// Eager work and graph capture must enqueue the same collectives on every
// stream. During replay only the graph launch rendezvous runs on the host.
class RankGate {
  public:
    enum class Op { Sum, Gather, Scatter, Expert, Prefill, Verify, Step, Decode, Action, Done };

    explicit RankGate(int ranks) : ranks_(ranks) {}

    void cancel(std::exception_ptr cause) {
        std::lock_guard lock(mutex_);
        if (!failure_)
            failure_ = cause;
        cv_.notify_all();
    }

    void wait(Op op, std::size_t count = 0) {
        std::unique_lock lock(mutex_);
        if (failure_)
            std::rethrow_exception(failure_);
        if (!arrived_) {
            op_ = op;
            count_ = count;
        }
        if (op != op_ || count != count_)
            fail("DM1 ranks disagree on the next collective");
        const auto epoch = epoch_;
        if (++arrived_ == ranks_) {
            arrived_ = 0;
            ++epoch_;
            cv_.notify_all();
            return;
        }
        if (!cv_.wait_for(lock, std::chrono::seconds(30),
                          [&] { return failure_ || epoch_ != epoch; }))
            fail("DM1 collective timed out waiting for a peer");
        if (failure_)
            std::rethrow_exception(failure_);
    }

  private:
    [[noreturn]] void fail(const char* message) {
        failure_ = std::make_exception_ptr(std::runtime_error(message));
        cv_.notify_all();
        std::rethrow_exception(failure_);
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::exception_ptr failure_;
    int ranks_, arrived_ = 0;
    std::size_t epoch_ = 0, count_ = 0;
    Op op_ = Op::Done;
};
} // namespace dm1

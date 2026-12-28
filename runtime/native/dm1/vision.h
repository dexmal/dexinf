#pragma once

#include "abi.h"
#include "common.h"

#include <array>
#include <string_view>
#include <utility>

namespace dm1 {

constexpr int64_t kMaxFleetViews = 4;
struct VisionFrames {
    Tensor current, history;
};
using VisionBatch = std::vector<VisionFrames>;

// Preprocess each RGB8 view once on the host; GPU ranks share the resized buffers.
VisionBatch resize_views(const Dm1View* views, int32_t count, int64_t image_rows,
                         int64_t video_rows);

// One CPU staging area per serialized TP group. All ranks see the same plan;
// only the caller advances the cache, after every rank has finished.
class VisionHistory {
  public:
    enum class Plan { Full, Calibrate, Audit, Reuse, Miss };

    void configure(std::string_view target, int tp, bool cot);
    void prepare(const uint8_t* data, int64_t frames);
    void commit();
    void vote(int rank, bool matches) {
        TORCH_CHECK(rank >= 0 && rank < tp_ && tp_ <= 4, "Invalid DM1 vision vote");
        votes_[rank] = matches;
    }
    Plan plan() const {
        return plan_;
    }
    int tail() const {
        return tail_;
    }
    const Tensor& pixels() const {
        return pixels_;
    }

  private:
    int tp_ = 1, tail_ = 0;
    bool prefetch_ = false, calibrated_ = false, audited_ = false;
    Plan plan_ = Plan::Full;
    std::array<bool, 4> votes_{};
    // Owned CPU RGB8 [time, camera, y, x, channel]. Never retain ABI pointers.
    Tensor pixels_, previous_raw_;
    std::array<Tensor, 2> snapshots_;
};

class Vision {
  public:
    Vision(const Weights& weights, const Rank& rank, bool cot = true, bool mixed = false);
    ~Vision();

    // Frames are CPU RGB8 in head, left_wrist, right_wrist order.
    // History contains only valid frames, ordered oldest first.
    // Returns contiguous image and video embeddings, respectively.
    std::pair<Tensor, Tensor> run(const Tensor& current, VisionHistory& history, bool cot);
    std::pair<Tensor, Tensor> run(const VisionBatch& views, bool cot);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dm1

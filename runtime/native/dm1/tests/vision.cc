#include "vision.h"

#include <ATen/Parallel.h>
#include <ATen/ops/_upsample_bicubic2d_aa.h>
#include <c10/core/InferenceMode.h>

using namespace dm1;

int main() {
    c10::InferenceMode inference;
    at::set_num_threads(1);
    using Plan = VisionHistory::Plan;
    VisionHistory group;
    int tp = 4;
    group.configure("nvidia/rtx4090", tp, true);
    auto sequence = at::randint(256, {24, 3, 480, 640, 3}, at::kByte);
    auto run = [&](const Tensor& input, Plan plan, int bad_rank = -1) {
        group.prepare(input.const_data_ptr<uint8_t>(), input.size(0));
        TORCH_CHECK(group.plan() == plan, "Unexpected vision plan");
        if (input.size(0) == 16) {
            auto src = input.flatten(0, 1).permute({0, 3, 1, 2});
            auto expected = at::_upsample_bicubic2d_aa(src, {192, 288}, false);
            TORCH_CHECK(group.pixels().flatten(0, 1).permute({0, 3, 1, 2}).equal(expected),
                        "History resize differs from full bicubic resize");
        }
        for (int rank = 0; rank < tp; ++rank)
            group.vote(rank, rank != bad_rank);
        group.commit();
    };

    // Reuse a single input allocation, as the production ABI permits.
    auto frames = at::empty_like(sequence.narrow(0, 0, 16));
    auto batch = [&](int offset) { return frames.copy_(sequence.narrow(0, offset, 16)); };
    run(batch(0), Plan::Calibrate);
    run(batch(1), Plan::Miss);
    run(batch(2), Plan::Audit);
    run(batch(3), Plan::Reuse);
    run(batch(4), Plan::Reuse);
    batch(5);
    frames[13][2].zero_();
    run(frames, Plan::Miss);
    run(batch(6), Plan::Reuse);
    run(batch(7), Plan::Miss);
    run(frames.narrow(0, 0, 15), Plan::Full);
    run(batch(8), Plan::Miss);
    group.prepare(nullptr, 0);
    TORCH_CHECK(group.plan() == Plan::Full && group.pixels().numel() == 0);

    // A single failed vote must disable compact vision for the entire group.
    tp = 2;
    group.configure("nvidia/pro6000", tp, false);
    TORCH_CHECK(group.tail() == 4);
    run(batch(0), Plan::Calibrate);
    run(batch(1), Plan::Miss);
    run(batch(2), Plan::Audit, 1);
    run(batch(3), Plan::Full);

    group.configure("nvidia/h100", 4, false);
    TORCH_CHECK(!group.tail());
    group.configure("nvidia/h100", 4, true);
    TORCH_CHECK(group.tail() == 2);
    group.configure("nvidia/h100", 8, true);
    TORCH_CHECK(!group.tail());
}

#include "commit.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace dm1 {
namespace {
// The first input is the previously verified greedy token. predictions[i] is
// the next token after consuming input i. Padding must never advance the cache.
__global__ void accept_prefix(const int64_t* packet, const int64_t* predictions, int width,
                              int64_t* token, int64_t* slot, int64_t* pos, int64_t* reply) {
    int keep = 1;
    while (keep < width && keep < packet[width] && packet[keep - 1] != 248046 &&
           packet[keep] == predictions[keep - 1])
        ++keep;
    *slot += keep;
    *pos += keep;
    *token = predictions[keep - 1];
    reply[0] = keep;
    reply[1] = *token;
}

// The last row is already live. Earlier rows have contiguous snapshots across
// all recurrent layers. Copy both arrays in one launch, preserving their bits.
__global__ void restore_prefix(const int64_t* reply, int width, int4* states, const int4* snapshots,
                               int n, int4* tails, const int4* tail_snapshots, int m) {
    const int keep = int(reply[0]);
    if (keep == width)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        states[i] = snapshots[(keep - 1) * n + i];
    if (i < m)
        tails[i] = tail_snapshots[(keep - 1) * m + i];
}
} // namespace

void commit_verified(const Tensor& packet, const Tensor& predictions, Tensor& states,
                     const Tensor& snapshots, Tensor& tails, const Tensor& tail_snapshots,
                     Tensor& token, Tensor& slot, Tensor& pos, Tensor& reply) {
    const int width = predictions.numel();
    TORCH_CHECK(width >= 2 && width <= 8 && packet.numel() == width + 1 && reply.numel() == 2 &&
                    token.numel() == 1 && slot.numel() == 1 && pos.numel() == 1 &&
                    predictions.is_contiguous() && packet.is_contiguous() && reply.is_contiguous(),
                "invalid DM1 verification packet");
    const int n = states.nbytes() / sizeof(int4);
    const int m = tails.nbytes() / sizeof(int4);
    TORCH_CHECK(n > 0 && m > 0 && states.is_contiguous() && snapshots.is_contiguous() &&
                    tails.is_contiguous() && tail_snapshots.is_contiguous() &&
                    states.nbytes() == n * sizeof(int4) && tails.nbytes() == m * sizeof(int4) &&
                    snapshots.nbytes() >= (width - 1) * states.nbytes() &&
                    tail_snapshots.nbytes() >= (width - 1) * tails.nbytes(),
                "invalid DM1 verification snapshots");
    for (const auto* data :
         std::initializer_list<const Tensor*>{&states, &snapshots, &tails, &tail_snapshots})
        TORCH_CHECK(data->is_cuda() && data->device() == token.device() &&
                        reinterpret_cast<uintptr_t>(data->data_ptr()) % alignof(int4) == 0,
                    "invalid DM1 snapshot storage");
    for (const auto* data :
         std::initializer_list<const Tensor*>{&packet, &predictions, &slot, &pos, &reply})
        TORCH_CHECK(data->device() == token.device(), "mismatched DM1 commit device");
    const auto stream = c10::cuda::getCurrentCUDAStream();
    accept_prefix<<<1, 1, 0, stream>>>(packet.data_ptr<int64_t>(), predictions.data_ptr<int64_t>(),
                                       width, token.data_ptr<int64_t>(), slot.data_ptr<int64_t>(),
                                       pos.data_ptr<int64_t>(), reply.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    restore_prefix<<<(std::max(n, m) + 255) / 256, 256, 0, stream>>>(
        reply.data_ptr<int64_t>(), width, static_cast<int4*>(states.data_ptr()),
        static_cast<const int4*>(snapshots.data_ptr()), n, static_cast<int4*>(tails.data_ptr()),
        static_cast<const int4*>(tail_snapshots.data_ptr()), m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace dm1

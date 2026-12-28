#pragma once

#include "common.h"

namespace dm1 {
// All arguments are device tensors with stable addresses during graph replay.
// The packet holds K input IDs followed by the number of valid inputs.
void commit_verified(const Tensor& packet, const Tensor& predictions, Tensor& states,
                     const Tensor& snapshots, Tensor& tails, const Tensor& tail_snapshots,
                     Tensor& token, Tensor& slot, Tensor& pos, Tensor& reply);
} // namespace dm1

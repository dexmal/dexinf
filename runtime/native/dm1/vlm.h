#pragma once

#include "common.h"

namespace dm1 {

namespace vlm_cuda {
// Resolved before graph capture. The Hopper TP1 path also changes gate/up storage.
enum class W8Mode { Standard, HopperSingle, BlackwellSingle, HopperEight };

constexpr W8Mode w8_mode(int sm, int tp) {
    if (tp == 1 && sm == 90)
        return W8Mode::HopperSingle;
    if (tp == 1 && sm == 120)
        return W8Mode::BlackwellSingle;
    if (tp == 8 && sm == 90)
        return W8Mode::HopperEight;
    return W8Mode::Standard;
}

Tensor pack_gate_up(const Tensor& quantized);
Tensor gemv(const Tensor& input, const Tensor& weight, const Tensor& scales, bool swiglu,
            W8Mode mode);
} // namespace vlm_cuda

class Vlm {
  public:
    Vlm(const Weights& weights, const Rank& rank, int width, bool mixed = false);
    ~Vlm();

    // Validate the full checkpoint on CPU before slicing any rank-local weights.
    static void validate_weights(const Weights& weights);

    Tensor prefill(const Tensor& ids, const Tensor& positions, const Tensor& img_idx,
                   const Tensor& vid_idx, const Tensor& images, const Tensor& videos,
                   bool cot = true);
    Tensor step(const Tensor& token, const Tensor& offset, const Tensor& mrope);
    // Each prediction verifies the next proposal. The caller rolls back rejected slots.
    Tensor verify(const Tensor& tokens, const Tensor& offset, const Tensor& mrope);
    const KV& kv() const;
    void commit(const Tensor& packet, const Tensor& predictions, Tensor& token, Tensor& slot,
                Tensor& pos, Tensor& reply);

    // Select the last accepted recurrent state. Later KV rows remain masked.
    void accept(int count, int width);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dm1

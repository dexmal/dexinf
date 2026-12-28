#pragma once

#include "common.h"

namespace dm1 {

// Rank-local modules, loaded before graph capture and kept alive through replay.
class PrefillKernels {
  public:
    PrefillKernels(int tp, bool cot, bool mixed = false);
    ~PrefillKernels();
    Tensor advance(const Tensor& projected, const Tensor& weight, Tensor& tail, const Tensor& tails,
                   const Tensor& neg, const Tensor& bias, Tensor& state,
                   const Tensor& states) const;
    Tensor decode_attention(const Tensor& x, const Tensor& qw, const Tensor& kw, const Tensor& cos,
                            const Tensor& sin, Tensor& k, Tensor& v, int heads, const Tensor& slot,
                            Tensor& parts, Tensor& lse) const;
    Tensor normalize(const Tensor& input, const Tensor& weight) const;
    Tensor gated(const Tensor& input, const Tensor& gate, const Tensor& weight, bool cot) const;
    Tensor pack(const Tensor& x, const Tensor& qw, const Tensor& kw, const Tensor& cos,
                const Tensor& sin, Tensor& k, Tensor& v, int heads) const;
    Tensor attention(const Tensor& attn, const Tensor& x, bool cot) const;
    Tensor swiglu(const Tensor& projected, bool cot) const;
    Tensor delta(const Tensor& conv, const Tensor& gates, const Tensor& neg_a,
                 const Tensor& dt_bias, Tensor& state) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class VisionKernels {
  public:
    VisionKernels();
    ~VisionKernels();
    void rope(const Tensor& packed, const Tensor& cos, const Tensor& sin, Tensor& q, Tensor& k,
              Tensor& v) const;
    void norm(const Tensor& hidden, const Tensor& projected, Tensor& residual, Tensor& normalized,
              const Tensor& weight, const Tensor& bias) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ExpertKernels {
  public:
    explicit ExpertKernels(int tp);
    ~ExpertKernels();
    void adapt(Tensor& hidden, const Tensor& weight, const Tensor& modulation, const Tensor& output,
               const Tensor& delta = {}, const Tensor& gates = {}) const;
    Tensor attend(const Tensor& projected, const Tensor& qw, const Tensor& kw, const Tensor& cos,
                  const Tensor& sin, const Tensor& k, const Tensor& v, const Tensor& visible) const;
    Tensor swiglu(const Tensor& projected) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dm1

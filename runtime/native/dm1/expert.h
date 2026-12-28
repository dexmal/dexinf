#pragma once

#include "common.h"

namespace dm1 {

class Expert {
  public:
    Expert(const Weights&, const Rank&);
    ~Expert();

    Tensor run(const Tensor& noise, const KV& kv, const Tensor& visible, const Tensor& suffix_pos,
               const Tensor& invalid_action);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dm1

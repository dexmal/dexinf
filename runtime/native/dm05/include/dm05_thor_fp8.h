#pragma once

#include "dm05_cublaslt.h"
#include "dm05_device_weights.h"

#include <memory>

namespace dm05 {

// Extends the existing runtime/profile with quantized weights and scratch only.
class ThorFp8Weights {
  public:
    ThorFp8Weights(const char* path, std::size_t suffix_length, cudaStream_t stream);
    ~ThorFp8Weights();
    const DeviceTensorView& Get(const std::string& name) const;
    float Scalar(const std::string& name) const;
    std::vector<std::uint16_t> Rope(const char* kind, const char* function) const;

  private:
    std::unique_ptr<WeightPack> host_;
    std::unique_ptr<DeviceWeightPack> device_;
};

class ThorFp8Profile {
  public:
    ThorFp8Profile(int bucket, int suffix_length, int image_count, ThorFp8Weights& weights,
                   CublasLtContext& context, cudaStream_t stream);
    ~ThorFp8Profile();
    void Prefix(const DeviceWeightPack& base, void* hidden, void* keys, void* values,
                const void* cos_sliding, const void* sin_sliding, const void* cos_full,
                const void* sin_full, const void* mask, const void* types, const void* image_groups,
                cudaStream_t stream);
    void SuffixLayer(int layer, const DeviceWeightPack& base, const void* input, void* output,
                     const void* input_modulation, const void* mlp_modulation,
                     const void* next_modulation, const void* cos, const void* sin,
                     const void* prefix_keys, const void* prefix_values, const void* prefix_visible,
                     cudaStream_t stream);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace dm05

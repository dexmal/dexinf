#ifndef DM05_FASTINFER_WEIGHT_PACK_H_
#define DM05_FASTINFER_WEIGHT_PACK_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace dm05 {

enum class PackedDtype : std::uint8_t {
    kBf16 = 1,
    kF32 = 2,
    kByte = 3,
};

struct PackedTensorView {
    std::string_view name;
    PackedDtype dtype;
    std::span<const std::uint64_t> shape;
    const void* data;
    std::size_t bytes;
    std::uint64_t file_offset;
};

class WeightPack {
  public:
    static std::unique_ptr<WeightPack> Open(const std::string& path, std::string* error);

    ~WeightPack();
    WeightPack(const WeightPack&) = delete;
    WeightPack& operator=(const WeightPack&) = delete;

    const PackedTensorView* Find(std::string_view name) const;
    std::span<const PackedTensorView> tensors() const {
        return views_;
    }
    std::size_t file_bytes() const {
        return mapped_bytes_;
    }

  private:
    WeightPack() = default;
    bool Initialize(const std::string& path, std::string* error);

    int file_descriptor_ = -1;
    const std::byte* mapped_data_ = nullptr;
    std::size_t mapped_bytes_ = 0;
    std::vector<std::string> names_;
    std::vector<std::vector<std::uint64_t>> shapes_;
    std::vector<PackedTensorView> views_;
};

} // namespace dm05

#endif // DM05_FASTINFER_WEIGHT_PACK_H_

#include "dm05_weight_pack.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace dm05 {
namespace {

constexpr std::array<std::byte, 8> kMagic = {std::byte{'D'}, std::byte{'M'}, std::byte{'0'},
                                             std::byte{'5'}, std::byte{'W'}, std::byte{'G'},
                                             std::byte{'T'}, std::byte{0}};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::size_t kFixedHeaderBytes = 24;
constexpr std::uint64_t kTensorAlignment = 256;

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

std::string ErrnoMessage(std::string_view operation, const std::string& path) {
    return std::string(operation) + " " + path + ": " + std::strerror(errno);
}

bool CheckedAdd(std::size_t left, std::size_t right, std::size_t* output) {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        return false;
    }
    *output = left + right;
    return true;
}

bool ReadU16(const std::byte* data, std::size_t size, std::size_t* cursor, std::uint16_t* value) {
    std::size_t end = 0;
    if (!CheckedAdd(*cursor, 2, &end) || end > size) {
        return false;
    }
    *value = std::to_integer<std::uint8_t>(data[*cursor]) |
             (std::to_integer<std::uint8_t>(data[*cursor + 1]) << 8);
    *cursor = end;
    return true;
}

bool ReadU32(const std::byte* data, std::size_t size, std::size_t* cursor, std::uint32_t* value) {
    std::size_t end = 0;
    if (!CheckedAdd(*cursor, 4, &end) || end > size) {
        return false;
    }
    std::uint32_t result = 0;
    for (int index = 0; index < 4; ++index) {
        result |= static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(data[*cursor + index]))
                  << (8 * index);
    }
    *value = result;
    *cursor = end;
    return true;
}

bool ReadU64(const std::byte* data, std::size_t size, std::size_t* cursor, std::uint64_t* value) {
    std::size_t end = 0;
    if (!CheckedAdd(*cursor, 8, &end) || end > size) {
        return false;
    }
    std::uint64_t result = 0;
    for (int index = 0; index < 8; ++index) {
        result |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(data[*cursor + index]))
                  << (8 * index);
    }
    *value = result;
    *cursor = end;
    return true;
}

std::size_t AlignUp(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

} // namespace

std::unique_ptr<WeightPack> WeightPack::Open(const std::string& path, std::string* error) {
    auto pack = std::unique_ptr<WeightPack>(new WeightPack());
    if (!pack->Initialize(path, error)) {
        return nullptr;
    }
    return pack;
}

WeightPack::~WeightPack() {
    if (mapped_data_ != nullptr) {
        munmap(const_cast<std::byte*>(mapped_data_), mapped_bytes_);
    }
    if (file_descriptor_ >= 0) {
        close(file_descriptor_);
    }
}

const PackedTensorView* WeightPack::Find(std::string_view name) const {
    const auto found =
        std::lower_bound(views_.begin(), views_.end(), name,
                         [](const PackedTensorView& tensor, std::string_view candidate) {
                             return tensor.name < candidate;
                         });
    if (found == views_.end() || found->name != name) {
        return nullptr;
    }
    return &*found;
}

bool WeightPack::Initialize(const std::string& path, std::string* error) {
    file_descriptor_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_descriptor_ < 0) {
        SetError(error, ErrnoMessage("cannot open", path));
        return false;
    }
    struct stat status {};
    if (fstat(file_descriptor_, &status) != 0) {
        SetError(error, ErrnoMessage("cannot stat", path));
        return false;
    }
    if (status.st_size < static_cast<off_t>(kFixedHeaderBytes)) {
        SetError(error, "weight pack is smaller than its fixed header");
        return false;
    }
    if (static_cast<std::uintmax_t>(status.st_size) > std::numeric_limits<std::size_t>::max()) {
        SetError(error, "weight pack is too large for this process");
        return false;
    }
    mapped_bytes_ = static_cast<std::size_t>(status.st_size);
    void* mapping = mmap(nullptr, mapped_bytes_, PROT_READ, MAP_PRIVATE, file_descriptor_, 0);
    if (mapping == MAP_FAILED) {
        mapped_data_ = nullptr;
        SetError(error, ErrnoMessage("cannot mmap", path));
        return false;
    }
    mapped_data_ = static_cast<const std::byte*>(mapping);

    if (!std::equal(kMagic.begin(), kMagic.end(), mapped_data_)) {
        SetError(error, "weight pack has invalid magic bytes");
        return false;
    }
    std::size_t cursor = 8;
    std::uint32_t version = 0;
    std::uint32_t tensor_count = 0;
    std::uint64_t index_bytes_u64 = 0;
    if (!ReadU32(mapped_data_, mapped_bytes_, &cursor, &version) ||
        !ReadU32(mapped_data_, mapped_bytes_, &cursor, &tensor_count) ||
        !ReadU64(mapped_data_, mapped_bytes_, &cursor, &index_bytes_u64)) {
        SetError(error, "weight pack fixed header is truncated");
        return false;
    }
    if (version != kFormatVersion && version != 2) {
        SetError(error, "unsupported weight-pack format version " + std::to_string(version));
        return false;
    }
    if (index_bytes_u64 > std::numeric_limits<std::size_t>::max()) {
        SetError(error, "weight-pack index is too large");
        return false;
    }
    const std::size_t index_bytes = static_cast<std::size_t>(index_bytes_u64);
    std::size_t index_end = 0;
    if (!CheckedAdd(kFixedHeaderBytes, index_bytes, &index_end) || index_end > mapped_bytes_) {
        SetError(error, "weight-pack index extends past end of file");
        return false;
    }

    names_.reserve(tensor_count);
    shapes_.reserve(tensor_count);
    views_.reserve(tensor_count);
    std::unordered_set<std::string> unique_names;
    cursor = kFixedHeaderBytes;
    for (std::uint32_t tensor_index = 0; tensor_index < tensor_count; ++tensor_index) {
        const std::size_t entry_start = cursor;
        std::uint16_t name_bytes = 0;
        if (!ReadU16(mapped_data_, index_end, &cursor, &name_bytes) || cursor + 2 > index_end) {
            SetError(error, "weight-pack tensor entry is truncated");
            return false;
        }
        const auto dtype =
            static_cast<PackedDtype>(std::to_integer<std::uint8_t>(mapped_data_[cursor++]));
        const std::uint8_t rank = std::to_integer<std::uint8_t>(mapped_data_[cursor++]);
        std::uint32_t reserved = 0;
        std::uint64_t file_offset = 0;
        std::uint64_t tensor_bytes_u64 = 0;
        if (!ReadU32(mapped_data_, index_end, &cursor, &reserved) ||
            !ReadU64(mapped_data_, index_end, &cursor, &file_offset) ||
            !ReadU64(mapped_data_, index_end, &cursor, &tensor_bytes_u64)) {
            SetError(error, "weight-pack tensor metadata is truncated");
            return false;
        }
        const std::uint64_t element_bytes = dtype == PackedDtype::kBf16   ? 2
                                            : dtype == PackedDtype::kF32  ? 4
                                            : dtype == PackedDtype::kByte ? 1
                                                                          : 0;
        if (reserved != 0 || element_bytes == 0 || (version == 1 && dtype != PackedDtype::kBf16)) {
            SetError(error, "weight-pack tensor uses unsupported metadata");
            return false;
        }
        std::vector<std::uint64_t> shape;
        shape.reserve(rank);
        std::uint64_t elements = 1;
        for (std::uint8_t dimension_index = 0; dimension_index < rank; ++dimension_index) {
            std::uint64_t dimension = 0;
            if (!ReadU64(mapped_data_, index_end, &cursor, &dimension) || dimension == 0 ||
                elements > std::numeric_limits<std::uint64_t>::max() / dimension) {
                SetError(error, "weight-pack tensor has invalid shape");
                return false;
            }
            elements *= dimension;
            shape.push_back(dimension);
        }
        std::size_t name_end = 0;
        if (!CheckedAdd(cursor, name_bytes, &name_end) || name_end > index_end) {
            SetError(error, "weight-pack tensor name is truncated");
            return false;
        }
        std::string name(reinterpret_cast<const char*>(mapped_data_ + cursor), name_bytes);
        cursor = AlignUp(name_end - entry_start, 8) + entry_start;
        if (cursor > index_end || !unique_names.insert(name).second) {
            SetError(error, "weight pack has an invalid or duplicate tensor name");
            return false;
        }
        if (elements > std::numeric_limits<std::uint64_t>::max() / element_bytes ||
            elements * element_bytes != tensor_bytes_u64 ||
            tensor_bytes_u64 > std::numeric_limits<std::size_t>::max() ||
            file_offset % kTensorAlignment != 0 || file_offset < index_end ||
            file_offset > mapped_bytes_ || tensor_bytes_u64 > mapped_bytes_ - file_offset) {
            SetError(error, "weight-pack tensor " + name + " has invalid storage metadata");
            return false;
        }
        names_.push_back(std::move(name));
        shapes_.push_back(std::move(shape));
        views_.push_back(PackedTensorView{
            .name = names_.back(),
            .dtype = dtype,
            .shape = shapes_.back(),
            .data = mapped_data_ + file_offset,
            .bytes = static_cast<std::size_t>(tensor_bytes_u64),
            .file_offset = file_offset,
        });
    }
    if (cursor != index_end) {
        SetError(error, "weight-pack index has trailing bytes");
        return false;
    }

    std::vector<const PackedTensorView*> storage_order;
    storage_order.reserve(views_.size());
    for (const auto& view : views_) {
        storage_order.push_back(&view);
    }
    std::sort(storage_order.begin(), storage_order.end(),
              [](const PackedTensorView* left, const PackedTensorView* right) {
                  return left->file_offset < right->file_offset;
              });
    for (std::size_t index = 1; index < storage_order.size(); ++index) {
        const auto& previous = *storage_order[index - 1];
        const auto& current = *storage_order[index];
        if (previous.file_offset + previous.bytes > current.file_offset) {
            SetError(error, "weight-pack tensor storage regions overlap");
            return false;
        }
    }
    std::sort(views_.begin(), views_.end(),
              [](const PackedTensorView& left, const PackedTensorView& right) {
                  return left.name < right.name;
              });
    return true;
}

} // namespace dm05

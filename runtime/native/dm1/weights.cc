#include "common.h"

#include <cstring>
#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dm1 {
struct Weights::Impl {
    std::shared_ptr<char> mapping;
    nlohmann::json tensors;
    size_t start;
    size_t size;
};

Weights::Weights(int fd) : impl_(std::make_unique<Impl>()) {
    // Use the same descriptor that Rust hashed, even if the path changes during startup.
    struct stat st {};
    TORCH_CHECK(fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 8,
                "invalid DM1 weights file");
    auto& m = *impl_;
    m.size = st.st_size;
    void* ptr = mmap(nullptr, m.size, PROT_READ, MAP_PRIVATE, fd, 0);
    TORCH_CHECK(ptr != MAP_FAILED, "cannot map DM1 weights");
    m.mapping =
        std::shared_ptr<char>(static_cast<char*>(ptr), [n = m.size](char* p) { munmap(p, n); });
    uint64_t len;
    std::memcpy(&len, ptr, 8);
    TORCH_CHECK(len <= m.size - 8 && len <= 100000000, "invalid safetensors header");
    m.start = 8 + len;
    m.tensors = nlohmann::json::parse(m.mapping.get() + 8, m.mapping.get() + m.start);
}

Weights::~Weights() = default;

Tensor Weights::get(const std::string& key) const {
    const auto& m = *impl_;
    const auto& record = m.tensors.at(key);
    const auto& offsets = record.at("data_offsets");
    size_t begin = offsets.at(0), end = offsets.at(1);
    TORCH_CHECK(record.at("dtype") == "F32" && begin < end && end <= m.size - m.start &&
                    (m.start + begin) % sizeof(float) == 0,
                "invalid DM1 tensor: ", key);
    auto shape = record.at("shape").get<std::vector<int64_t>>();
    size_t bytes = sizeof(float);
    for (auto dim : shape) {
        TORCH_CHECK(dim > 0 && size_t(dim) <= (end - begin) / bytes, "invalid shape: ", key);
        bytes *= dim;
    }
    TORCH_CHECK(bytes == end - begin, "invalid tensor size: ", key);
    return at::from_blob(
        m.mapping.get() + m.start + begin, shape, [keep = m.mapping](void*) {}, at::kFloat);
}
} // namespace dm1

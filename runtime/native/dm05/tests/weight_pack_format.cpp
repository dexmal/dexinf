#include "dm05_weight_pack.h"

#include <unistd.h>

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void Put(std::vector<unsigned char>& bytes, std::size_t offset, std::uint64_t value,
         std::size_t size) {
    for (std::size_t i = 0; i < size; ++i)
        bytes.at(offset + i) = value >> (i * 8);
}

std::vector<unsigned char> Fixture(unsigned version, unsigned dtype, std::size_t element_bytes) {
    std::vector<unsigned char> bytes(256 + 2 * element_bytes);
    const char magic[] = "DM05WGT";
    for (int i = 0; i < 8; ++i)
        bytes[i] = magic[i];
    Put(bytes, 8, version, 4);
    Put(bytes, 12, 1, 4);  // tensor count
    Put(bytes, 16, 40, 8); // index size
    Put(bytes, 24, 1, 2);  // name size
    Put(bytes, 26, dtype, 1);
    Put(bytes, 27, 1, 1); // rank
    Put(bytes, 32, 256, 8);
    Put(bytes, 40, 2 * element_bytes, 8);
    Put(bytes, 48, 2, 8); // shape[0]
    bytes[56] = 'x';
    return bytes;
}

void Check(const std::vector<unsigned char>& bytes, bool expected) {
    char path[] = "/tmp/dm05-weight-format-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0)
        throw std::runtime_error("mkstemp failed");
    const auto written = write(fd, bytes.data(), bytes.size());
    close(fd);
    std::string error;
    auto pack = dm05::WeightPack::Open(path, &error);
    unlink(path);
    if (written != static_cast<ssize_t>(bytes.size()))
        throw std::runtime_error("fixture write failed");
    if (static_cast<bool>(pack) != expected)
        throw std::runtime_error("unexpected weight-pack result: " + error);
    if (pack && (!pack->Find("x") || pack->Find("x")->shape[0] != 2))
        throw std::runtime_error("fixture tensor missing");
}
} // namespace

int main() {
    try {
        Check(Fixture(1, 1, 2), true); // existing BF16 format
        Check(Fixture(2, 1, 2), true);
        Check(Fixture(2, 2, 4), true); // FP32 scales
        Check(Fixture(2, 3, 1), true); // packed FP8/FP4/INT8
        Check(Fixture(1, 2, 4), false);
        Check(Fixture(1, 3, 1), false);
        Check(Fixture(2, 4, 1), false);
        Check(Fixture(3, 1, 2), false);
        auto bad = Fixture(2, 2, 4);
        Put(bad, 48, std::numeric_limits<std::uint64_t>::max(), 8);
        Check(bad, false); // element-byte multiplication overflow
        bad = Fixture(2, 3, 1);
        Put(bad, 32, 0, 8);
        Check(bad, false); // cannot alias header/index
        bad = Fixture(2, 2, 4);
        bad.pop_back();
        Check(bad, false);
        bad = Fixture(2, 2, 4);
        Put(bad, 32, 257, 8);
        Check(bad, false); // alignment
        std::cout << "weight-pack v1/v2: 12 checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

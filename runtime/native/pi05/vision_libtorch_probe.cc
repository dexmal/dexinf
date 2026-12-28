// Standalone no-Python validation caller. It is not a full policy executable.
#include "vision_libtorch.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T> std::vector<T> read_exact(const char* path, size_t count) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream || stream.tellg() != static_cast<std::streamoff>(count * sizeof(T)))
        throw std::runtime_error(std::string("Input byte count differs: ") + path);
    stream.seekg(0);
    std::vector<T> result(count);
    if (!stream.read(reinterpret_cast<char*>(result.data()), count * sizeof(T)))
        throw std::runtime_error("Cannot read input");
    return result;
}

int main(int argc, char** argv) {
    // artifact GPU image0 expected0 [image1 expected1 ...]
    if (argc < 5 || (argc - 3) % 2 != 0) {
        std::cerr << "Usage: vision-probe artifact GPU image-f32 expected-bf16 [...]\n";
        return 2;
    }
    void* handle = nullptr;
    try {
        if (pi05_vision_create(argv[1], std::stoi(argv[2]), &handle))
            throw std::runtime_error(pi05_vision_last_error());
        for (int index = 3; index < argc; index += 2) {
            auto image = read_exact<float>(argv[index], 3 * 224 * 224);
            auto expected = read_exact<uint16_t>(argv[index + 1], 256 * 2048);
            std::vector<uint16_t> actual(expected.size());
            if (pi05_vision_forward(handle, image.data(), image.size(), actual.data(),
                                    actual.size()))
                throw std::runtime_error(pi05_vision_last_error());
            size_t mismatches = 0;
            for (size_t i = 0; i < actual.size(); ++i)
                mismatches += actual[i] != expected[i];
            std::cout << "{\"case\":" << (index - 3) / 2 << ",\"elements\":" << actual.size()
                      << ",\"bf16_mismatches\":" << mismatches << "}\n";
            if (mismatches)
                throw std::runtime_error("LibTorch vision differs from saved oracle");
        }
        if (pi05_vision_destroy(handle))
            throw std::runtime_error(pi05_vision_last_error());
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        if (handle)
            pi05_vision_destroy(handle);
        return 1;
    }
}

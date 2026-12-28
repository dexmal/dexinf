#include "dm05_debug_dump.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class TemporaryDirectory {
  public:
    TemporaryDirectory() {
        std::array<char, 64> pattern{};
        const std::string value =
            (std::filesystem::temp_directory_path() / "dm05-debug-dump-XXXXXX").string();
        if (value.size() + 1 > pattern.size()) {
            throw std::runtime_error("temporary directory template is too long");
        }
        std::copy(value.begin(), value.end(), pattern.begin());
        char* created = ::mkdtemp(pattern.data());
        if (created == nullptr) {
            throw std::runtime_error("cannot create temporary directory");
        }
        path_ = created;
    }

    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    const std::filesystem::path& path() const {
        return path_;
    }

  private:
    std::filesystem::path path_;
};

void Expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Callable> void ExpectFailure(Callable&& callable, const std::string& message) {
    try {
        callable();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

} // namespace

int main() {
    try {
        TemporaryDirectory temporary;
        const auto target = temporary.path() / "prefix_key_0.bf16";
        const std::array<unsigned char, 6> first = {0, 1, 2, 3, 4, 5};
        const std::array<unsigned char, 3> replacement = {9, 9, 9};

        static_cast<void>(::unsetenv("DM05_DEBUG_DUMP_DIR"));
        Expect(!dm05::debug_dump::ConfiguredDirectory().has_value(),
               "unset debug dump environment must disable dumping");
        if (::setenv("DM05_DEBUG_DUMP_DIR", temporary.path().c_str(), 1) != 0) {
            throw std::runtime_error("cannot set debug dump environment");
        }
        Expect(dm05::debug_dump::ConfiguredDirectory() == temporary.path(),
               "configured debug dump directory mismatch");
        dm05::debug_dump::RequireExistingDirectory(temporary.path());
        const std::array<std::filesystem::path, 1> targets = {target};
        dm05::debug_dump::RequireTargetsAbsent(targets);
        dm05::debug_dump::WriteExclusive(target, first.data(), first.size());

        ExpectFailure([&] { dm05::debug_dump::RequireTargetsAbsent(targets); },
                      "preflight must reject an existing target");
        ExpectFailure(
            [&] {
                dm05::debug_dump::WriteExclusive(target, replacement.data(), replacement.size());
            },
            "exclusive writer must reject an existing target");

        std::ifstream stream(target, std::ios::binary);
        const std::vector<unsigned char> observed((std::istreambuf_iterator<char>(stream)),
                                                  std::istreambuf_iterator<char>());
        Expect(observed == std::vector<unsigned char>(first.begin(), first.end()),
               "failed overwrite attempt changed the original dump");

        if (::setenv("DM05_DEBUG_DUMP_DIR", "", 1) != 0) {
            throw std::runtime_error("cannot set empty debug dump environment");
        }
        ExpectFailure([] { static_cast<void>(dm05::debug_dump::ConfiguredDirectory()); },
                      "empty debug dump environment must fail closed");
        static_cast<void>(::unsetenv("DM05_DEBUG_DUMP_DIR"));
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

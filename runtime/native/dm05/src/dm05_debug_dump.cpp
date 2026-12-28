#include "dm05_debug_dump.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>

namespace dm05::debug_dump {
namespace {

std::runtime_error SystemError(const std::string& operation, const std::filesystem::path& path,
                               int error_number) {
    return std::runtime_error(operation + " " + path.string() + ": " + std::strerror(error_number));
}

} // namespace

std::optional<std::filesystem::path> ConfiguredDirectory() {
    const char* value = std::getenv("DM05_DEBUG_DUMP_DIR");
    if (value == nullptr) {
        return std::nullopt;
    }
    if (value[0] == '\0') {
        throw std::invalid_argument("DM05_DEBUG_DUMP_DIR must not be empty");
    }
    return std::filesystem::path(value);
}

void RequireExistingDirectory(const std::filesystem::path& directory) {
    std::error_code error;
    const std::filesystem::file_status status = std::filesystem::status(directory, error);
    if (error) {
        throw std::runtime_error("cannot inspect DM05_DEBUG_DUMP_DIR " + directory.string() + ": " +
                                 error.message());
    }
    if (!std::filesystem::is_directory(status)) {
        throw std::invalid_argument("DM05_DEBUG_DUMP_DIR is not an existing directory: " +
                                    directory.string());
    }
}

void RequireTargetsAbsent(std::span<const std::filesystem::path> targets) {
    for (const auto& target : targets) {
        std::error_code error;
        const std::filesystem::file_status status = std::filesystem::symlink_status(target, error);
        if (error && error != std::errc::no_such_file_or_directory) {
            throw std::runtime_error("cannot inspect debug dump target " + target.string() + ": " +
                                     error.message());
        }
        if (!error && status.type() != std::filesystem::file_type::not_found) {
            throw std::runtime_error("refusing to overwrite debug dump target: " + target.string());
        }
    }
}

void WriteExclusive(const std::filesystem::path& path, const void* data, std::size_t bytes) {
    if (bytes != 0 && data == nullptr) {
        throw std::invalid_argument("debug dump source is null for " + path.string());
    }
    const int descriptor = ::open(
        path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (descriptor < 0) {
        throw SystemError("cannot create debug dump", path, errno);
    }

    const auto* cursor = static_cast<const unsigned char*>(data);
    std::size_t remaining = bytes;
    while (remaining != 0) {
        const ssize_t written = ::write(descriptor, cursor, remaining);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            const int error_number = written < 0 ? errno : EIO;
            static_cast<void>(::close(descriptor));
            static_cast<void>(::unlink(path.c_str()));
            throw SystemError("cannot write debug dump", path, error_number);
        }
        cursor += static_cast<std::size_t>(written);
        remaining -= static_cast<std::size_t>(written);
    }
    if (::close(descriptor) != 0) {
        const int error_number = errno;
        static_cast<void>(::unlink(path.c_str()));
        throw SystemError("cannot close debug dump", path, error_number);
    }
}

} // namespace dm05::debug_dump

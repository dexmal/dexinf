#ifndef DM05_FASTINFER_DEBUG_DUMP_H_
#define DM05_FASTINFER_DEBUG_DUMP_H_

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>

namespace dm05::debug_dump {

std::optional<std::filesystem::path> ConfiguredDirectory();

void RequireExistingDirectory(const std::filesystem::path& directory);

void RequireTargetsAbsent(std::span<const std::filesystem::path> targets);

void WriteExclusive(const std::filesystem::path& path, const void* data, std::size_t bytes);

} // namespace dm05::debug_dump

#endif // DM05_FASTINFER_DEBUG_DUMP_H_

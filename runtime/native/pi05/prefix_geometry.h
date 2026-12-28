// Shared compile-time geometry for PI0.5 prefix-dependent native stages.
#pragma once

#ifndef PI05_PREFIX_TOKENS
#define PI05_PREFIX_TOKENS 968
#endif

#if PI05_PREFIX_TOKENS != 968 && PI05_PREFIX_TOKENS != 712 && PI05_PREFIX_TOKENS != 544 && PI05_PREFIX_TOKENS != 522
#error "PI05_PREFIX_TOKENS must be 968, 712, 544, or 522"
#endif

namespace pi05 {
inline constexpr int kPrefixTokens = PI05_PREFIX_TOKENS;
inline constexpr int kActionTokens = 10;
inline constexpr int kExpertKvTokens = kPrefixTokens + kActionTokens;
}  // namespace pi05

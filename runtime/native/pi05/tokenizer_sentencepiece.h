#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int pi05_tokenizer_create(const char* model, void** handle);
// Prompt has already been cleaned with the pinned PI0.5 rule. Encode with
// BOS, append separately encoded newline, truncate/pad to 200 tokens.
int pi05_tokenizer_encode(void* handle, const char* prompt, size_t bytes,
                          int32_t* tokens, uint8_t* mask, size_t capacity);
int pi05_tokenizer_destroy(void* handle);
const char* pi05_tokenizer_last_error(void);
#ifdef __cplusplus
}
#endif

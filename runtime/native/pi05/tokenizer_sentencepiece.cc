#include "tokenizer_sentencepiece.h"
#include "sentencepiece_processor.h"
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace {
thread_local char error_text[2048] = {};
struct Tokenizer {
    sentencepiece::SentencePieceProcessor processor;
    std::thread::id owner = std::this_thread::get_id();
};
template <typename F> int boundary(F fn) noexcept {
    try {
        error_text[0] = '\0';
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error_text, sizeof(error_text), "%s", e.what());
    } catch (...) {
        std::snprintf(error_text, sizeof(error_text), "Unknown SentencePiece error");
    }
    return -1;
}
void check(const sentencepiece::util::Status& status) {
    if (!status.ok())
        throw std::runtime_error(status.ToString());
}
Tokenizer* owned(void* handle) {
    if (!handle)
        throw std::invalid_argument("Null PI0.5 tokenizer");
    auto* value = static_cast<Tokenizer*>(handle);
    if (value->owner != std::this_thread::get_id())
        throw std::runtime_error("PI0.5 tokenizer thread differs");
    return value;
}
} // namespace
extern "C" const char* pi05_tokenizer_last_error() {
    return error_text;
}
extern "C" int pi05_tokenizer_create(const char* path, void** out) {
    if (out)
        *out = nullptr;
    return boundary([&] {
        if (!path || !out)
            throw std::invalid_argument("Invalid PI0.5 tokenizer creation");
        auto value = std::make_unique<Tokenizer>();
        check(value->processor.Load(path));
        if (value->processor.GetPieceSize() != 257152 || value->processor.bos_id() != 2)
            throw std::invalid_argument("PI0.5 SentencePiece vocabulary/BOS contract differs");
        *out = value.release();
    });
}
extern "C" int pi05_tokenizer_encode(void* handle, const char* prompt, size_t bytes,
                                     int32_t* tokens, uint8_t* mask, size_t capacity) {
    return boundary([&] {
        auto* value = owned(handle);
        if (!prompt || !tokens || !mask || capacity != 200)
            throw std::invalid_argument("Invalid PI0.5 tokenizer input");
        std::vector<int> ids, ending;
        check(value->processor.Encode(std::string(prompt, bytes), &ids));
        ids.insert(ids.begin(), value->processor.bos_id());
        check(value->processor.Encode("\n", &ending));
        ids.insert(ids.end(), ending.begin(), ending.end());
        std::fill_n(tokens, capacity, 0);
        std::fill_n(mask, capacity, 0);
        for (size_t i = 0; i < std::min(ids.size(), capacity); ++i) {
            tokens[i] = ids[i];
            mask[i] = 1;
        }
    });
}
extern "C" int pi05_tokenizer_destroy(void* handle) {
    return boundary([&] {
        if (handle)
            delete owned(handle);
    });
}

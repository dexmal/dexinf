#pragma once
#include <stddef.h>
#include <stdint.h>

// Serialized calls. Buffers are borrowed for one call and never retained by the engine.
struct Dm1Input {
    const uint8_t *current, *history;
    const int64_t *ids, *positions, *images, *videos;
    int64_t frames, length, image_count, video_count, visible, suffix_pos;
    uint64_t seed;
    const uint32_t* draft;
    int64_t draft_count;
};
struct Dm1Output {
    float actions[50 * 64], noise[50 * 64];
    uint32_t tokens[2560], count;
};

// One camera in prompt order. RGB8 is packed HWC for current and THWC for
// history. Target sizes are after resize and must be multiples of 32.
struct Dm1View {
    const uint8_t *current, *history;
    int64_t current_height, current_width, image_height, image_width;
    int64_t history_frames, history_height, history_width, video_height, video_width;
};

struct Dm1InputV2 {
    Dm1Input base;
    uint64_t action_mask;
    int32_t cot, view_count;
    const Dm1View* views;
};

extern "C" {
uint32_t dexinf_dm1_abi_version_v1(void);
void* dexinf_dm1_create_v1(int fd, const char* target, int first, int tp, int width, char* error,
                           size_t capacity);
// 0: actions are valid. +1: CoT ran out of space, no actions, next request is safe.
// -1: native failure. Discard the session before another request.
int dexinf_dm1_infer_v1(void* model, const Dm1Input* input, Dm1Output* output, char* error,
                        size_t capacity);
void dexinf_dm1_destroy_v1(void* model);

uint32_t dexinf_dm1_abi_version_v2(void);
// A zero width selects the supported speculative width for this topology.
void* dexinf_dm1_create_v2(int fd, const char* target, int first, int tp, int width, char* error,
                           size_t capacity);
// A zero view_count uses the v1 RGB buffers and geometry.
int dexinf_dm1_infer_v2(void* model, const Dm1InputV2* input, Dm1Output* output, char* error,
                        size_t capacity);
}

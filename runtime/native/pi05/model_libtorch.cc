// PI0.5 prepared-input model: same-process LibTorch plus verified CUDA stages.
#include "model_libtorch.h"
#include "prefix_geometry.h"
#include "stage_api_extensions.h"
#include "vision_trt.h"

#ifndef PI05_CUDA_ARCH_MAJOR
#define PI05_CUDA_ARCH_MAJOR 8
#endif
#ifndef PI05_CUDA_ARCH_MINOR
#define PI05_CUDA_ARCH_MINOR 9
#endif
#ifndef PI05_CUDA_PRODUCT
#define PI05_CUDA_PRODUCT "RTX 4090 D"
#endif
#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/core/InferenceMode.h>
#include <torch/script.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef PI05_INVARIANT_CACHE
#define PI05_INVARIANT_CACHE 1
#endif
#ifndef PI05_MASK_LAYOUT_CACHE
#define PI05_MASK_LAYOUT_CACHE 1
#endif
#ifndef PI05_PREFIX_GRAPH
#define PI05_PREFIX_GRAPH 0
#endif
#ifndef PI05_MASKED_IMAGE_CACHE
#define PI05_MASKED_IMAGE_CACHE 1
#endif
#ifndef PI05_GPU_PREFIX_ASSEMBLY
#define PI05_GPU_PREFIX_ASSEMBLY 1
#endif
static_assert(PI05_MASK_LAYOUT_CACHE == 0 || PI05_MASK_LAYOUT_CACHE == 1,
              "PI05_MASK_LAYOUT_CACHE must be 0 or 1");
static_assert(PI05_PREFIX_GRAPH == 0 || PI05_PREFIX_GRAPH == 1, "PI05_PREFIX_GRAPH must be 0 or 1");
static_assert(PI05_INVARIANT_CACHE == 0 || PI05_INVARIANT_CACHE == 1,
              "PI05_INVARIANT_CACHE must be 0 or 1");
static_assert(PI05_MASKED_IMAGE_CACHE == 0 || PI05_MASKED_IMAGE_CACHE == 1,
              "PI05_MASKED_IMAGE_CACHE must be 0 or 1");
static_assert(PI05_GPU_PREFIX_ASSEMBLY == 0 || PI05_GPU_PREFIX_ASSEMBLY == 1,
              "PI05_GPU_PREFIX_ASSEMBLY must be 0 or 1");

namespace {
using Tensor = at::Tensor;
using U16 = std::uint16_t;
thread_local char error_text[4096] = {};
constexpr int kPrefixTokens = pi05::kPrefixTokens;
constexpr int kExpertKvTokens = pi05::kExpertKvTokens;
constexpr int kImageTokenWidth = 256;
constexpr int kTextTokens = 200;
constexpr int kPhysicalTextTokens = kPrefixTokens == 544 ? 32 : kTextTokens;
constexpr int kPhysicalImageViews = kPrefixTokens == 968 ? 3 : 2;
constexpr int kTextOffset = kPhysicalImageViews * kImageTokenWidth;
static_assert(kTextOffset + kPhysicalTextTokens == kPrefixTokens,
              "PI0.5 prefix geometry is inconsistent");

void verify_prefix_geometry() {
    struct Query {
        const char* name;
        int (*tokens)();
    };
    const Query queries[] = {
        {"prefix norm", pi05_prefix_norm_prefix_tokens},
        {"prefix QKV", pi05_prefix_qkv_prefix_tokens},
        {"prefix RoPE", pi05_prefix_rope_prefix_tokens},
        {"prefix attention", pi05_prefix_attention_prefix_tokens},
        {"prefix attention output", pi05_prefix_attention_output_prefix_tokens},
        {"prefix MLP", pi05_prefix_mlp_prefix_tokens},
        {"prefix layout", pi05_libero_prefix_layout_prefix_tokens},
        {"expert attention", pi05_expert_attention_prefix_tokens},
    };
    for (const auto& query : queries) {
        if (query.tokens() != kPrefixTokens)
            throw std::runtime_error(std::string("PI0.5 native prefix geometry differs: ") +
                                     query.name);
    }
}

// Torch 2.7.1 may leave allocator capture state active if capture_end fails.
// Returning a recoverable ABI error would allow unsafe work in this process.
template <typename F> void capture_transition(F fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PI0.5 unrecoverable CUDA capture failure: %s\n", e.what());
        std::fflush(stderr);
        std::_Exit(70);
    } catch (...) {
        std::fprintf(stderr, "PI0.5 unrecoverable CUDA capture failure\n");
        std::fflush(stderr);
        std::_Exit(70);
    }
}

template <typename F, typename... A> void check(F fn, A... args) {
    char error[2048] = {};
    int status = fn(args..., error, sizeof(error));
    if (status)
        throw std::runtime_error(std::string("PI0.5 native stage: ") + error);
}

struct Stage {
    void* handle = nullptr;
    void (*destroy)(void*) = nullptr;
    ~Stage() {
        if (handle)
            destroy(handle);
    }
};
struct PrefixLayer {
    Stage *norm, *qkv, *attention, *output, *post, *mlp;
};
struct ExpertLayer {
    Stage *norm, *post, *qkv, *attention, *output, *mlp;
};
struct PrefixBuffers {
    Tensor norm, q, k, v, rotated, cache_k, cache_v, context, residual, post, next;
};
struct ExpertBuffers {
    Tensor mod, norm, gate, q, k, v, rotated_q, rotated_k, context, residual, post_mod, post,
        post_gate;
};

// Optional diagnostic backend. The BF16 model has no TensorRT dependency
// unless the caller explicitly loads a reviewed helper and engine.
struct VisionTrt {
    void* library = nullptr;
    void* handle = nullptr;
    decltype(&pi05_vision_trt_create) create = nullptr;
    decltype(&pi05_vision_trt_enqueue) enqueue = nullptr;
    decltype(&pi05_vision_trt_destroy) destroy = nullptr;
    decltype(&pi05_vision_trt_last_error) error = nullptr;
    decltype(&pi05_vision_trt_info) info = nullptr;
    template <typename T> T symbol(const char* name) {
        dlerror();
        void* address = dlsym(library, name);
        const char* failure = dlerror();
        if (failure || !address)
            throw std::runtime_error(std::string("PI0.5 vision TRT missing symbol: ") + name);
        return reinterpret_cast<T>(address);
    }
    VisionTrt(const char* helper, const char* engine, int device) {
        library = dlopen(helper, RTLD_NOW | RTLD_LOCAL);
        if (!library)
            throw std::runtime_error(std::string("PI0.5 vision TRT load: ") + dlerror());
        try {
            create = symbol<decltype(create)>("pi05_vision_trt_create");
            enqueue = symbol<decltype(enqueue)>("pi05_vision_trt_enqueue");
            destroy = symbol<decltype(destroy)>("pi05_vision_trt_destroy");
            error = symbol<decltype(error)>("pi05_vision_trt_last_error");
            info = symbol<decltype(info)>("pi05_vision_trt_info");
            if (create(engine, device, &handle))
                throw std::runtime_error(error(nullptr));
            Pi05VisionTrtInfo metadata{};
            if (info(handle, &metadata, sizeof(metadata)))
                throw std::runtime_error(error(handle));
            if (metadata.abi_version != 1 ||
                metadata.input_elements != PI05_VISION_TRT_INPUT_ELEMENTS ||
                metadata.output_elements != PI05_VISION_TRT_OUTPUT_ELEMENTS)
                throw std::runtime_error("PI0.5 vision TRT helper ABI differs");
        } catch (...) {
            if (handle && destroy)
                destroy(handle);
            dlclose(library);
            library = nullptr;
            handle = nullptr;
            throw;
        }
    }
    ~VisionTrt() {
        if (handle && destroy(handle))
            std::fprintf(stderr, "PI0.5 vision TRT destroy: %s\n", error(nullptr));
        if (library)
            dlclose(library);
    }
};

struct PrefixTrt {
    void* library = nullptr;
    void* handle = nullptr;
    decltype(&pi05_prefix_trt_create) create = nullptr;
    decltype(&pi05_prefix_trt_enqueue) enqueue = nullptr;
    decltype(&pi05_prefix_trt_destroy) destroy = nullptr;
    decltype(&pi05_prefix_trt_last_error) error = nullptr;
    decltype(&pi05_prefix_trt_info) info = nullptr;
    template <typename T> T symbol(const char* name) {
        dlerror();
        void* address = dlsym(library, name);
        const char* failure = dlerror();
        if (failure || !address)
            throw std::runtime_error(std::string("PI0.5 prefix TRT missing symbol: ") + name);
        return reinterpret_cast<T>(address);
    }
    PrefixTrt(const char* helper, const char* engine, int device) {
        library = dlopen(helper, RTLD_NOW | RTLD_LOCAL);
        if (!library)
            throw std::runtime_error(std::string("PI0.5 prefix TRT load: ") + dlerror());
        try {
            create = symbol<decltype(create)>("pi05_prefix_trt_create");
            enqueue = symbol<decltype(enqueue)>("pi05_prefix_trt_enqueue");
            destroy = symbol<decltype(destroy)>("pi05_prefix_trt_destroy");
            error = symbol<decltype(error)>("pi05_prefix_trt_last_error");
            info = symbol<decltype(info)>("pi05_prefix_trt_info");
            if (create(engine, device, kPrefixTokens, &handle))
                throw std::runtime_error(error(nullptr));
            Pi05PrefixTrtInfo metadata{};
            if (info(handle, &metadata, sizeof(metadata)))
                throw std::runtime_error(error(handle));
            if (metadata.abi_version != 1 || metadata.rows != kPrefixTokens ||
                metadata.input_elements != kPrefixTokens * 2048 ||
                metadata.output_elements != kPrefixTokens * 2048)
                throw std::runtime_error("PI0.5 prefix TRT helper ABI differs");
        } catch (...) {
            if (handle && destroy)
                destroy(handle);
            dlclose(library);
            library = nullptr;
            handle = nullptr;
            throw;
        }
    }
    ~PrefixTrt() {
        if (handle && destroy(handle))
            std::fprintf(stderr, "PI0.5 prefix TRT destroy: %s\n", error(nullptr));
        if (library)
            dlclose(library);
    }
};

class Weights {
    std::map<std::string, const Pi05Weight*> entries;

  public:
    Weights(const Pi05Weight* weights, size_t count, size_t expected, size_t expected_f32) {
        if (!weights || count != expected)
            throw std::invalid_argument("PI0.5 inference tensor count differs");
        size_t f32 = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto& w = weights[i];
            if (!w.name || !w.data || !w.shape || !w.rank || w.rank > 4 ||
                (w.dtype != PI05_WEIGHT_BF16 && w.dtype != PI05_WEIGHT_F32) ||
                !entries.emplace(w.name, &w).second)
                throw std::invalid_argument("Invalid or duplicate PI0.5 weight descriptor");
            f32 += w.dtype == PI05_WEIGHT_F32;
        }
        if (f32 != expected_f32)
            throw std::invalid_argument("PI0.5 mixed-dtype tensor inventory differs");
    }
    const U16* bf(const std::string& name, std::initializer_list<int64_t> shape) const {
        auto found = entries.find(name);
        if (found == entries.end())
            throw std::invalid_argument("Missing PI0.5 weight: " + name);
        const auto& w = *found->second;
        size_t elements = 1;
        for (auto value : shape)
            elements *= value;
        if (w.rank != shape.size() || w.elements != elements ||
            !std::equal(shape.begin(), shape.end(), w.shape))
            throw std::invalid_argument("PI0.5 weight shape differs: " + name);
        if (w.dtype != PI05_WEIGHT_BF16)
            throw std::invalid_argument("PI0.5 BF16 weight dtype differs: " + name);
        return static_cast<const U16*>(w.data);
    }
    Tensor fp(const std::string& name, std::initializer_list<int64_t> shape) const {
        auto found = entries.find(name);
        if (found == entries.end())
            throw std::invalid_argument("Missing PI0.5 weight: " + name);
        const auto& w = *found->second;
        size_t elements = 1;
        for (auto value : shape)
            elements *= value;
        if (w.rank != shape.size() || w.elements != elements ||
            !std::equal(shape.begin(), shape.end(), w.shape))
            throw std::invalid_argument("PI0.5 weight shape differs: " + name);
        if (w.dtype == PI05_WEIGHT_F32)
            return at::from_blob(const_cast<void*>(w.data), at::IntArrayRef(shape),
                                 at::TensorOptions().dtype(at::kFloat));
        if (w.dtype == PI05_WEIGHT_BF16)
            return at::from_blob(const_cast<void*>(w.data), at::IntArrayRef(shape),
                                 at::TensorOptions().dtype(at::kBFloat16))
                .to(at::kFloat);
        throw std::invalid_argument("PI0.5 FP32-compatible weight dtype differs: " + name);
    }
};

struct Sampling {
    Pi05SamplingMode mode;
    int steps;
    float target_time;
    float velocity_clip;
    bool snapflow() const {
        return mode == PI05_SAMPLING_SNAPFLOW1;
    }
};

Sampling parse_sampling(const Pi05SamplingConfig& value) {
    if (value.abi_version != 1 || value.struct_size != sizeof(Pi05SamplingConfig))
        throw std::invalid_argument("PI0.5 sampling ABI differs");
    const auto mode = static_cast<Pi05SamplingMode>(value.mode);
    if (mode == PI05_SAMPLING_LEGACY_EULER_T10 && value.diffusion_steps == 10 &&
        value.target_time == 0.0f && value.velocity_clip == 0.0f)
        return {mode, 10, 0.0f, 0.0f};
    if (mode == PI05_SAMPLING_RAW_EULER_N1 && value.diffusion_steps == 1 &&
        value.target_time == 0.0f && value.velocity_clip == 0.0f)
        return {mode, 1, 0.0f, 0.0f};
    if (mode == PI05_SAMPLING_SNAPFLOW1 && value.diffusion_steps == 1 &&
        value.target_time == 0.0f && value.velocity_clip == 20.0f)
        return {mode, 1, 0.0f, 20.0f};
    if (mode == PI05_SAMPLING_RAW_EULER_STEPS && value.diffusion_steps >= 1 &&
        value.diffusion_steps <= 10 && value.target_time == 0.0f && value.velocity_clip == 0.0f)
        return {mode, static_cast<int>(value.diffusion_steps), 0.0f, 0.0f};
    throw std::invalid_argument("Unsupported PI0.5 sampling configuration");
}

class Model {
  public:
    int gpu;
    Sampling sampling;
    c10::Device device;
    std::thread::id owner;
    torch::jit::Module vision;
    c10::cuda::CUDAStream stream;
    // Stages outlive every buffer and captured graph that refers to them.
    std::vector<std::unique_ptr<Stage>> stages;
    std::vector<PrefixLayer> prefix;
    std::vector<ExpertLayer> expert;
    Stage *text, *prefix_rope, *expert_rope, *conditioning, *final_norm, *projection;
    std::vector<U16> cosine, sine, embeddings;
    std::vector<U16> compact_text_host;
    std::vector<float> cached_third_image;
    std::vector<U16> cached_third_host;
    std::array<float, 256> image_lut;
    std::vector<PrefixBuffers> pb;
    std::vector<ExpertBuffers> eb;
    std::vector<Tensor> hidden;
    Tensor prefix_input, prefix_mask, prefix_cos, prefix_sin, expert_mask, positions;
    Tensor token_ids_device, cached_third_device;
    Tensor compact_text_device;
    std::unique_ptr<VisionTrt> vision_trt;
    Tensor vision_trt_input, vision_trt_output;
    std::array<std::unique_ptr<PrefixTrt>, 17> prefix_trt;
    std::array<Tensor, 17> prefix_trt_output;
    Tensor initial, action, condition, target_condition, modulation, normalized, gate, velocity, dt,
        times, target_time_embedding, result;
    // [diffusion step, AdaRMS site, modulation]. Site order is each layer's
    // input/post norm followed by the final norm.
    Tensor cached_conditions, cached_modulations;
    bool use_mask_layout_cache = PI05_MASK_LAYOUT_CACHE != 0;
    bool mask_layout_cached = false;
    std::array<uint8_t, kTextTokens> cached_token_mask{};
    std::uint64_t mask_layout_preparations = 0, mask_layout_hits = 0;
    bool use_prefix_graph = PI05_PREFIX_GRAPH != 0;
    bool use_invariant_cache = PI05_INVARIANT_CACHE != 0;
    bool use_masked_image_cache = PI05_MASKED_IMAGE_CACHE != 0;
    bool use_gpu_prefix_assembly = PI05_GPU_PREFIX_ASSEMBLY != 0;
    bool third_image_cached = false;
    std::uint64_t vision_executions = 0;
    std::uint64_t masked_image_cache_hits = 0;
    std::uint64_t changed_third_fallbacks = 0;
    bool has_successful_forward = false;
    bool poisoned = false;
    int diagnostic_capture_failure = 0;
    std::unique_ptr<at::cuda::CUDAGraph> graph, prefix_graph;

    Tensor bf(std::initializer_list<int64_t> shape) {
        return at::empty(at::IntArrayRef(shape),
                         at::TensorOptions().device(device).dtype(at::kBFloat16));
    }
    Tensor fp(std::initializer_list<int64_t> shape) {
        return at::empty(at::IntArrayRef(shape),
                         at::TensorOptions().device(device).dtype(at::kFloat));
    }
    template <typename F, typename... A> Stage* create(F fn, void (*destroy)(void*), A... args) {
        auto s = std::make_unique<Stage>();
        s->destroy = destroy;
        check(fn, gpu, args..., &s->handle);
        Stage* result = s.get();
        stages.push_back(std::move(s));
        return result;
    }
    Stage* adarms(const Weights& w, const std::string& base) {
        auto weight = w.fp(base + ".weight", {3072, 1024});
        auto bias = w.fp(base + ".bias", {3072});
        return create(pi05_adarms_create, pi05_adarms_destroy, weight.data_ptr<float>(),
                      bias.data_ptr<float>(), 1e-6f);
    }

    Model(const char* artifact, int index, const Pi05Weight* raw, size_t count, Sampling configured)
        : gpu(index), sampling(configured), device(c10::kCUDA, index),
          owner(std::this_thread::get_id()), vision(torch::jit::load(artifact, device)),
          stream(c10::cuda::getStreamFromPool(false, index)), cosine(1024 * 256), sine(1024 * 256),
          embeddings(kPrefixTokens * 2048),
          compact_text_host(kPhysicalTextTokens < kTextTokens ? kTextTokens * 2048 : 0) {
        vision.eval();
        at::globalContext().setAllowTF32CuBLAS(false);
        at::globalContext().setAllowTF32CuDNN(false);
        verify_prefix_geometry();
        Weights w(raw, count, sampling.snapflow() ? 815 : 811, sampling.snapflow() ? 126 : 0);
        text = create(pi05_text_embedding_create, pi05_text_embedding_destroy,
                      w.bf("paligemma_with_expert.paligemma.lm_head.weight", {257152, 2048}));
        prefix_rope = create(pi05_prefix_rope_create, pi05_prefix_rope_destroy);
        expert_rope = create(pi05_expert_rope_create_generated, pi05_expert_rope_destroy, 1024);
        check(pi05_expert_rope_generate_table, 1024, cosine.data(), sine.data());
        std::vector<float> zero_prefix_mask(kPrefixTokens * kPrefixTokens),
            zero_expert_mask(10 * kExpertKvTokens);
        std::vector<U16> zero_kv(kPrefixTokens * 256);
        for (int i = 0; i < 18; ++i) {
            auto base = "paligemma_with_expert.paligemma.model.language_model.layers." +
                        std::to_string(i) + ".";
            auto norm = w.fp(base + "input_layernorm.weight", {2048});
            auto post = w.fp(base + "post_attention_layernorm.weight", {2048});
            PrefixLayer p;
            p.norm = create(pi05_prefix_norm_create, pi05_prefix_norm_destroy,
                            norm.data_ptr<float>(), 1e-6f);
            p.post = create(pi05_prefix_norm_create, pi05_prefix_norm_destroy,
                            post.data_ptr<float>(), 1e-6f);
            p.qkv = create(pi05_prefix_qkv_create, pi05_prefix_qkv_destroy,
                           w.bf(base + "self_attn.q_proj.weight", {2048, 2048}),
                           w.bf(base + "self_attn.k_proj.weight", {256, 2048}),
                           w.bf(base + "self_attn.v_proj.weight", {256, 2048}));
            p.attention = create(pi05_prefix_attention_create, pi05_prefix_attention_destroy,
                                 zero_prefix_mask.data());
            p.output =
                create(pi05_prefix_attention_output_create, pi05_prefix_attention_output_destroy,
                       w.bf(base + "self_attn.o_proj.weight", {2048, 2048}));
            p.mlp = create(pi05_prefix_mlp_create, pi05_prefix_mlp_destroy,
                           w.bf(base + "mlp.gate_proj.weight", {16384, 2048}),
                           w.bf(base + "mlp.up_proj.weight", {16384, 2048}),
                           w.bf(base + "mlp.down_proj.weight", {2048, 16384}));
            prefix.push_back(p);
            PrefixBuffers b{bf({1, kPrefixTokens, 2048}), bf({1, kPrefixTokens, 2048}),
                            bf({1, kPrefixTokens, 256}),  bf({1, kPrefixTokens, 256}),
                            bf({1, kPrefixTokens, 2048}), bf({1, kPrefixTokens, 256}),
                            bf({1, kPrefixTokens, 256}),  bf({1, kPrefixTokens, 2048}),
                            bf({1, kPrefixTokens, 2048}), bf({1, kPrefixTokens, 2048}),
                            bf({1, kPrefixTokens, 2048})};
            pb.push_back(std::move(b));
            auto ebase =
                "paligemma_with_expert.gemma_expert.model.layers." + std::to_string(i) + ".";
            ExpertLayer e;
            e.norm = adarms(w, ebase + "input_layernorm.dense");
            e.post = adarms(w, ebase + "post_attention_layernorm.dense");
            e.qkv = create(pi05_expert_qkv_create, pi05_expert_qkv_destroy,
                           w.bf(ebase + "self_attn.q_proj.weight", {2048, 1024}),
                           w.bf(ebase + "self_attn.k_proj.weight", {256, 1024}),
                           w.bf(ebase + "self_attn.v_proj.weight", {256, 1024}));
            e.attention = create(pi05_expert_attention_create, pi05_expert_attention_destroy,
                                 zero_kv.data(), zero_kv.data(), zero_expert_mask.data());
            e.output =
                create(pi05_expert_attention_output_create, pi05_expert_attention_output_destroy,
                       w.bf(ebase + "self_attn.o_proj.weight", {1024, 2048}));
            e.mlp = create(pi05_expert_mlp_create, pi05_expert_mlp_destroy,
                           w.bf(ebase + "mlp.gate_proj.weight", {4096, 1024}),
                           w.bf(ebase + "mlp.up_proj.weight", {4096, 1024}),
                           w.bf(ebase + "mlp.down_proj.weight", {1024, 4096}));
            expert.push_back(e);
            eb.push_back({fp({3072}), bf({1, 10, 1024}), bf({1024}), bf({1, 10, 2048}),
                          bf({1, 10, 256}), bf({1, 10, 256}), bf({1, 10, 2048}), bf({1, 10, 256}),
                          bf({1, 10, 2048}), bf({1, 10, 1024}), fp({3072}), bf({1, 10, 1024}),
                          bf({1024})});
            hidden.push_back(bf({1, 10, 1024}));
        }
        hidden.push_back(bf({1, 10, 1024}));
        auto aw = w.fp("action_in_proj.weight", {1024, 32}),
             ab = w.fp("action_in_proj.bias", {1024});
        auto tw = w.fp("time_mlp_in.weight", {1024, 1024}), tb = w.fp("time_mlp_in.bias", {1024});
        auto ow = w.fp("time_mlp_out.weight", {1024, 1024}), ob = w.fp("time_mlp_out.bias", {1024});
        if (sampling.snapflow()) {
            auto tiw = w.fp("target_time_mlp.in_proj.weight", {1024, 1024});
            auto tib = w.fp("target_time_mlp.in_proj.bias", {1024});
            auto tow = w.fp("target_time_mlp.out_proj.weight", {1024, 1024});
            auto tob = w.fp("target_time_mlp.out_proj.bias", {1024});
            conditioning = create(pi05_conditioning_create_with_target, pi05_conditioning_destroy,
                                  aw.data_ptr<float>(), ab.data_ptr<float>(), tw.data_ptr<float>(),
                                  tb.data_ptr<float>(), ow.data_ptr<float>(), ob.data_ptr<float>(),
                                  tiw.data_ptr<float>(), tib.data_ptr<float>(),
                                  tow.data_ptr<float>(), tob.data_ptr<float>());
        } else {
            conditioning = create(pi05_conditioning_create, pi05_conditioning_destroy,
                                  aw.data_ptr<float>(), ab.data_ptr<float>(), tw.data_ptr<float>(),
                                  tb.data_ptr<float>(), ow.data_ptr<float>(), ob.data_ptr<float>());
        }
        final_norm = adarms(w, "paligemma_with_expert.gemma_expert.model.norm.dense");
        auto pw = w.fp("action_out_proj.weight", {32, 1024}),
             pbb = w.fp("action_out_proj.bias", {32});
        projection = create(pi05_action_projection_create, pi05_action_projection_destroy,
                            pw.data_ptr<float>(), pbb.data_ptr<float>());
        prefix_input = bf({1, kPrefixTokens, 2048});
        prefix_mask = fp({kPrefixTokens, kPrefixTokens});
        prefix_cos = bf({1, kPrefixTokens, 256});
        prefix_sin = bf({1, kPrefixTokens, 256});
        expert_mask = fp({10, kExpertKvTokens});
        positions = at::empty({10}, at::TensorOptions().device(device).dtype(at::kInt));
        token_ids_device = at::empty({200}, at::TensorOptions().device(device).dtype(at::kInt));
        if constexpr (kPhysicalTextTokens < kTextTokens)
            compact_text_device = bf({1, kTextTokens, 2048});
        cached_third_device = bf({1, 256, 2048});
        initial = fp({1, 10, 32});
        action = fp({1, 10, 1024});
        condition = fp({1, 1024});
        if (sampling.snapflow())
            target_condition = fp({1, 1024});
        modulation = fp({3072});
        normalized = bf({1, 10, 1024});
        gate = bf({1, 1, 1024});
        velocity = fp({1, 10, 32});
        dt = at::full({}, -1.0f / static_cast<float>(sampling.steps),
                      at::TensorOptions().device(device).dtype(at::kFloat));
        std::vector<float> table(sampling.steps * 1024);
        float step = 1.0f;
        const float delta = -1.0f / static_cast<float>(sampling.steps);
        for (int i = 0; i < sampling.steps; ++i) {
            check(pi05_conditioning_time_embedding, step, table.data() + i * 1024);
            step += delta;
        }
        times = at::from_blob(table.data(), {sampling.steps, 1024},
                              at::TensorOptions().dtype(at::kFloat))
                    .to(device);
        if (sampling.snapflow()) {
            std::array<float, 1024> target{};
            check(pi05_conditioning_time_embedding, sampling.target_time, target.data());
            target_time_embedding =
                at::from_blob(target.data(), {1, 1024}, at::TensorOptions().dtype(at::kFloat))
                    .to(device);
        }
        // Raw-pointer CUDA stages do not participate in PyTorch's cross-stream
        // dependency tracking. Finish the table upload before the pool stream
        // consumes it, then finish preparation before construction returns.
        c10::cuda::getCurrentCUDAStream(gpu).synchronize();
        cached_conditions = fp({sampling.steps, 1024});
        cached_modulations = fp({sampling.steps, 37, 3072});
        if (sampling.snapflow())
            enqueue(pi05_conditioning_prepare_target_device, conditioning,
                    target_time_embedding.data_ptr(), target_condition.data_ptr());
        for (int fixed_step = 0; fixed_step < sampling.steps; ++fixed_step) {
            auto fixed_condition = cached_conditions[fixed_step];
            enqueue(pi05_conditioning_prepare_device, conditioning, times[fixed_step].data_ptr(),
                    fixed_condition.data_ptr());
            if (sampling.snapflow())
                enqueue(pi05_conditioning_add_target_device, conditioning,
                        fixed_condition.data_ptr(), target_condition.data_ptr());
            for (int i = 0; i < 18; ++i) {
                enqueue(pi05_adarms_prepare_device, expert[i].norm, fixed_condition.data_ptr(),
                        cached_modulations[fixed_step][2 * i].data_ptr());
                enqueue(pi05_adarms_prepare_device, expert[i].post, fixed_condition.data_ptr(),
                        cached_modulations[fixed_step][2 * i + 1].data_ptr());
            }
            enqueue(pi05_adarms_prepare_device, final_norm, fixed_condition.data_ptr(),
                    cached_modulations[fixed_step][36].data_ptr());
        }
        stream.synchronize();
        // Match the Python CUDA uint8->FP32 pipeline, including operation order.
        auto pixels = at::arange(256, at::TensorOptions().device(device).dtype(at::kFloat));
        auto values = pixels.div(255.0).mul(2.0).sub(1.0).to(at::kCPU);
        std::memcpy(image_lut.data(), values.const_data_ptr(), 256 * sizeof(float));
        c10::cuda::getCurrentCUDAStream(gpu).synchronize();
    }

    ~Model() {
        try {
            c10::cuda::CUDAGuard guard(device);
            stream.synchronize();
            graph.reset();
            prefix_graph.reset();
        } catch (...) {
            graph.reset();
            prefix_graph.reset();
        }
        // The helper synchronizes its borrowed CUDA stream before freeing state.
        // Release it while this Model still owns that stream and its I/O tensors.
        vision_trt.reset();
        for (auto& backend : prefix_trt)
            backend.reset();
    }
    template <typename F, typename... A> void enqueue(F fn, Stage* stage, A... args) {
        check(fn, stage->handle, args..., static_cast<void*>(stream.stream()));
    }
    // Reference-fidelity operators are deliberately selected only by the
    // trained SnapFlow sampling contract.  Legacy T10 and raw N1 continue to
    // use the established CUDA stages above.  Keep these ATen sequences aligned
    // with the pinned OpenPI GemmaRMSNorm and eager_attention_forward paths.
    void reference_adarms_apply(const Tensor& input, const Tensor& modulation, Tensor& output,
                                Tensor& output_gate) {
        auto variance = at::mean(at::square(input.to(at::kFloat)), {-1}, true);
        auto normalized = at::mul(input, at::rsqrt(at::add(variance, 1e-6f)));
        // The Python dense output is [B,3072] and is unsqueezed to
        // [B,1,3072] before chunking.  Restore that layout from the cached flat
        // modulation so TensorIterator sees the same broadcast strides.
        auto broadcast = modulation.view({1, 1, 3072});
        auto scale = broadcast.narrow(2, 0, 1024);
        auto shift = broadcast.narrow(2, 1024, 1024);
        auto value = at::add(at::mul(normalized, at::add(scale, 1.0f)), shift);
        output.copy_(value.to(at::kBFloat16));
        output_gate.copy_(
            broadcast.narrow(2, 2048, 1024).to(at::kBFloat16).reshape(output_gate.sizes()));
    }
    void reference_expert_attention(int layer, const Tensor& query, const Tensor& suffix_key,
                                    const Tensor& suffix_value, Tensor& output) {
        // OpenPI's pointwise RoPE preserves the transposed [B,H,S,D] strides;
        // retain the same non-contiguous query layout for eager matmul.
        auto query_heads = query.view({1, 10, 8, 256}).transpose(1, 2);
        auto key = at::cat({pb[layer].cache_k, suffix_key}, 1).unsqueeze(1);
        auto value = at::cat({pb[layer].cache_v, suffix_value}, 1).unsqueeze(1);
        // Match repeat_kv(x, 8): [B,1,L,D] -> expand [B,1,8,L,D]
        // -> reshape [B,8,L,D].  With one KV head this retains a stride-zero
        // broadcast over heads, exactly as the reference implementation.
        key = key.unsqueeze(2)
                  .expand({1, 1, 8, kExpertKvTokens, 256})
                  .reshape({1, 8, kExpertKvTokens, 256});
        value = value.unsqueeze(2)
                    .expand({1, 1, 8, kExpertKvTokens, 256})
                    .reshape({1, 8, kExpertKvTokens, 256});
        auto weights = at::mul(at::matmul(query_heads, key.transpose(2, 3)), 0.0625f);
        weights = at::add(weights, expert_mask.view({1, 1, 10, kExpertKvTokens}));
        weights = at::softmax(weights, -1, at::kFloat).to(query_heads.scalar_type());
        auto context = at::matmul(weights, value).transpose(1, 2).contiguous();
        output.copy_(context.reshape(output.sizes()));
    }
    void upload(Tensor& destination, const void* data, at::ScalarType type) {
        auto source = at::from_blob(const_cast<void*>(data), destination.sizes(),
                                    at::TensorOptions().dtype(type));
        destination.copy_(source); // blocking transfer; the caller's CPU storage can then die
    }
    Tensor steps() {
        Tensor x = initial;
        for (int step = 0; step < sampling.steps; ++step) {
            if (use_invariant_cache)
                enqueue(pi05_conditioning_apply_device, conditioning, x.data_ptr(),
                        action.data_ptr());
            else
                enqueue(pi05_conditioning_run_device, conditioning, x.data_ptr(),
                        times[step].data_ptr(), action.data_ptr(), condition.data_ptr());
            if (!use_invariant_cache && sampling.snapflow())
                enqueue(pi05_conditioning_add_target_device, conditioning, condition.data_ptr(),
                        target_condition.data_ptr());
            hidden[0].copy_(action.to(at::kBFloat16));
            for (int i = 0; i < 18; ++i) {
                auto& e = expert[i];
                auto& b = eb[i];
                if (sampling.snapflow()) {
                    Tensor mod = use_invariant_cache ? cached_modulations[step][2 * i] : b.mod;
                    if (!use_invariant_cache)
                        enqueue(pi05_adarms_prepare_device, e.norm, condition.data_ptr(),
                                mod.data_ptr());
                    reference_adarms_apply(hidden[i], mod, b.norm, b.gate);
                } else if (use_invariant_cache)
                    enqueue(pi05_adarms_apply_device, e.norm, hidden[i].data_ptr(),
                            cached_modulations[step][2 * i].data_ptr(), b.norm.data_ptr(),
                            b.gate.data_ptr());
                else
                    enqueue(pi05_adarms_run_device, e.norm, hidden[i].data_ptr(),
                            condition.data_ptr(), b.mod.data_ptr(), b.norm.data_ptr(),
                            b.gate.data_ptr());
                enqueue(pi05_expert_qkv_run_device, e.qkv, b.norm.data_ptr(), b.q.data_ptr(),
                        b.k.data_ptr(), b.v.data_ptr());
                enqueue(pi05_expert_rope_run_device, expert_rope, b.q.data_ptr(), b.k.data_ptr(),
                        positions.data_ptr(), b.rotated_q.data_ptr(), b.rotated_k.data_ptr());
                if (sampling.snapflow())
                    reference_expert_attention(i, b.rotated_q, b.rotated_k, b.v, b.context);
                else
                    enqueue(pi05_expert_attention_run_device, e.attention, b.rotated_q.data_ptr(),
                            b.rotated_k.data_ptr(), b.v.data_ptr(), b.context.data_ptr());
                enqueue(pi05_expert_attention_output_run_device, e.output, b.context.data_ptr(),
                        hidden[i].data_ptr(), b.gate.data_ptr(), nullptr, b.residual.data_ptr());
                if (sampling.snapflow()) {
                    Tensor mod =
                        use_invariant_cache ? cached_modulations[step][2 * i + 1] : b.post_mod;
                    if (!use_invariant_cache)
                        enqueue(pi05_adarms_prepare_device, e.post, condition.data_ptr(),
                                mod.data_ptr());
                    reference_adarms_apply(b.residual, mod, b.post, b.post_gate);
                } else if (use_invariant_cache)
                    enqueue(pi05_adarms_apply_device, e.post, b.residual.data_ptr(),
                            cached_modulations[step][2 * i + 1].data_ptr(), b.post.data_ptr(),
                            b.post_gate.data_ptr());
                else
                    enqueue(pi05_adarms_run_device, e.post, b.residual.data_ptr(),
                            condition.data_ptr(), b.post_mod.data_ptr(), b.post.data_ptr(),
                            b.post_gate.data_ptr());
                enqueue(pi05_expert_mlp_run_device, e.mlp, b.post.data_ptr(), b.residual.data_ptr(),
                        b.post_gate.data_ptr(), nullptr, hidden[i + 1].data_ptr());
            }
            if (sampling.snapflow()) {
                Tensor mod = use_invariant_cache ? cached_modulations[step][36] : modulation;
                if (!use_invariant_cache)
                    enqueue(pi05_adarms_prepare_device, final_norm, condition.data_ptr(),
                            mod.data_ptr());
                reference_adarms_apply(hidden.back(), mod, normalized, gate);
            } else if (use_invariant_cache)
                enqueue(pi05_adarms_apply_device, final_norm, hidden.back().data_ptr(),
                        cached_modulations[step][36].data_ptr(), normalized.data_ptr(),
                        gate.data_ptr());
            else
                enqueue(pi05_adarms_run_device, final_norm, hidden.back().data_ptr(),
                        condition.data_ptr(), modulation.data_ptr(), normalized.data_ptr(),
                        gate.data_ptr());
            enqueue(pi05_action_projection_run_device, projection, normalized.data_ptr(),
                    velocity.data_ptr());
            // Preserve Python's FP32 operation boundaries. SnapFlow clips velocity
            // before its single subtraction; raw Euler modes retain separate mul/add.
            if (sampling.snapflow()) {
                // Python rejects a nonfinite velocity before clamping. Keep graph
                // replay asynchronous while preserving that failure: finite values
                // retain the exact clamp/subtract path; nonfinite values become NaN
                // and the existing output contract rejects them after replay.
                auto clipped =
                    at::where(at::isfinite(velocity),
                              at::clamp(velocity, -sampling.velocity_clip, sampling.velocity_clip),
                              at::full_like(velocity, std::numeric_limits<float>::quiet_NaN()));
                x = at::sub(x, clipped);
            } else
                x = at::add(x, at::mul(dt, velocity));
        }
        return x;
    }

    void prefix_layers() {
        Tensor x = prefix_input;
        for (int i = 0; i < 18; ++i) {
            auto& p = prefix[i];
            auto& b = pb[i];
            enqueue(pi05_prefix_norm_run_device, p.norm, x.data_ptr(), b.norm.data_ptr());
            enqueue(pi05_prefix_qkv_run_device, p.qkv, b.norm.data_ptr(), b.q.data_ptr(),
                    b.k.data_ptr(), b.v.data_ptr());
            enqueue(pi05_prefix_rope_run_device, prefix_rope, b.q.data_ptr(), b.k.data_ptr(),
                    b.v.data_ptr(), prefix_cos.data_ptr(), prefix_sin.data_ptr(),
                    b.rotated.data_ptr(), b.cache_k.data_ptr(), b.cache_v.data_ptr());
            if (i == 17)
                break; // Last layer's KV is still required by expert layer 17.
            enqueue(pi05_prefix_attention_run_device, p.attention, b.rotated.data_ptr(),
                    b.cache_k.data_ptr(), b.cache_v.data_ptr(), prefix_mask.data_ptr(),
                    b.context.data_ptr());
            enqueue(pi05_prefix_attention_output_run_device, p.output, b.context.data_ptr(),
                    x.data_ptr(), nullptr, b.residual.data_ptr());
            enqueue(pi05_prefix_norm_run_device, p.post, b.residual.data_ptr(), b.post.data_ptr());
            if (prefix_trt[i]) {
                auto& backend = *prefix_trt[i];
                if (backend.enqueue(
                        backend.handle, static_cast<const U16*>(b.post.const_data_ptr()),
                        kPrefixTokens * 2048, static_cast<U16*>(prefix_trt_output[i].data_ptr()),
                        kPrefixTokens * 2048, static_cast<void*>(stream.stream())))
                    throw std::runtime_error(backend.error(backend.handle));
                // Separate BF16 residual addition retains the native boundary.
                at::add_out(b.next, b.residual, prefix_trt_output[i]);
            } else {
                enqueue(pi05_prefix_mlp_run_device, p.mlp, b.post.data_ptr(), b.residual.data_ptr(),
                        nullptr, b.next.data_ptr());
            }
            x = b.next;
        }
    }

    void prepare_layout(const uint8_t* token_mask) {
        std::array<uint8_t, kPrefixTokens> valid{};
        std::fill(valid.begin(), valid.begin() + 512, 1);
        if constexpr (kPhysicalTextTokens < kTextTokens) {
            const auto count = std::count(token_mask, token_mask + kTextTokens, uint8_t{1});
            std::fill_n(valid.begin() + kTextOffset, count, uint8_t{1});
        } else
            std::copy(token_mask, token_mask + kTextTokens, valid.begin() + kTextOffset);
        std::array<int32_t, kPrefixTokens> prefix_positions;
        std::array<int32_t, 10> suffix_positions;
        std::vector<float> prefix_attention(kPrefixTokens * kPrefixTokens),
            suffix_attention(10 * kExpertKvTokens);
        check(pi05_libero_prefix_layout_generate, valid.data(), prefix_positions.data(),
              suffix_positions.data(), prefix_attention.data(), suffix_attention.data());
        if (suffix_positions.back() >= 1024)
            throw std::invalid_argument("PI0.5 rotary position exceeds table");
        std::vector<U16> cos(kPrefixTokens * 256), sin(kPrefixTokens * 256);
        for (int i = 0; i < kPrefixTokens; ++i) {
            int pos = prefix_positions[i];
            if (pos < -1 || pos >= 1024)
                throw std::invalid_argument("PI0.5 prefix rotary position differs");
            std::copy_n(cosine.data() + std::abs(pos) * 256, 256, cos.data() + i * 256);
            std::copy_n(sine.data() + std::abs(pos) * 256, 256, sin.data() + i * 256);
            if (pos < 0)
                for (int j = 0; j < 256; ++j)
                    sin[i * 256 + j] ^= 0x8000;
        }
        upload(prefix_mask, prefix_attention.data(), at::kFloat);
        upload(prefix_cos, cos.data(), at::kBFloat16);
        upload(prefix_sin, sin.data(), at::kBFloat16);
        upload(expert_mask, suffix_attention.data(), at::kFloat);
        upload(positions, suffix_positions.data(), at::kInt);
        std::copy(token_mask, token_mask + kTextTokens, cached_token_mask.begin());
        mask_layout_cached = true;
        ++mask_layout_preparations;
    }

    void forward(const float* images, const int32_t* tokens, const uint8_t* token_mask,
                 const float* noise, float* output) {
        if (owner != std::this_thread::get_id() || poisoned)
            throw std::runtime_error("PI0.5 model thread or poisoned-state violation");
        c10::cuda::CUDAGuard guard(device);
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard stream_guard(stream);
        try {
            std::array<int32_t, kTextTokens> compact_tokens{};
            const int32_t* effective_tokens = tokens;
            if constexpr (kPhysicalTextTokens < kTextTokens) {
                int target = 0;
                for (int i = 0; i < kTextTokens; ++i)
                    if (token_mask[i])
                        compact_tokens[target++] = tokens[i];
                effective_tokens = compact_tokens.data();
            }
            constexpr size_t kImageElements = 3 * 224 * 224;
            constexpr size_t kImageBytes = kImageElements * sizeof(float);
            const float* third_image = images + 2 * kImageElements;
            const bool reuse_third =
                kPhysicalImageViews == 3 && use_masked_image_cache && third_image_cached &&
                std::memcmp(third_image, cached_third_image.data(), kImageBytes) == 0;
            if (reuse_third)
                ++masked_image_cache_hits;
            else if (kPhysicalImageViews == 3 && use_masked_image_cache && third_image_cached)
                ++changed_third_fallbacks;
            if (vision_trt) {
                if ((kPhysicalImageViews != 2 && PI05_CUDA_ARCH_MAJOR != 11) ||
                    !use_gpu_prefix_assembly)
                    throw std::runtime_error(
                        "PI0.5 TRT vision requires two-view geometry and GPU assembly");
                if constexpr (kPhysicalImageViews == 3) {
                    if (!reuse_third) {
                        // The masked third view participates in the 968-token prefix.
                        // Encode it with the same FP8 engine used during calibration.
                        auto image =
                            at::from_blob(const_cast<float*>(third_image), {1, 3, 224, 224},
                                          at::TensorOptions().dtype(at::kFloat));
                        vision_trt_input.copy_(image.expand({2, 3, 224, 224}));
                        if (vision_trt->enqueue(
                                vision_trt->handle,
                                static_cast<const U16*>(vision_trt_input.const_data_ptr()),
                                PI05_VISION_TRT_INPUT_ELEMENTS,
                                static_cast<U16*>(vision_trt_output.data_ptr()),
                                PI05_VISION_TRT_OUTPUT_ELEMENTS,
                                static_cast<void*>(stream.stream())))
                            throw std::runtime_error(vision_trt->error(vision_trt->handle));
                        cached_third_device.copy_(vision_trt_output.narrow(0, 0, 1));
                        cached_third_image.assign(third_image, third_image + kImageElements);
                        third_image_cached = true;
                    }
                    prefix_input.narrow(1, 512, 256).copy_(cached_third_device);
                }
                upload(vision_trt_input, images, at::kFloat);
                if (vision_trt->enqueue(vision_trt->handle,
                                        static_cast<const U16*>(vision_trt_input.const_data_ptr()),
                                        PI05_VISION_TRT_INPUT_ELEMENTS,
                                        static_cast<U16*>(vision_trt_output.data_ptr()),
                                        PI05_VISION_TRT_OUTPUT_ELEMENTS,
                                        static_cast<void*>(stream.stream())))
                    throw std::runtime_error(vision_trt->error(vision_trt->handle));
                prefix_input.narrow(1, 0, 512).copy_(vision_trt_output.view({1, 512, 2048}));
                vision_executions += 2;
            } else
                for (int i = 0; i < kPhysicalImageViews; ++i) {
                    if (i == 2 && reuse_third) {
                        if (use_gpu_prefix_assembly)
                            prefix_input.narrow(1, 512, 256).copy_(cached_third_device);
                        else
                            std::memcpy(embeddings.data() + 512 * 2048, cached_third_host.data(),
                                        256 * 2048 * sizeof(U16));
                        continue;
                    }
                    auto image =
                        at::from_blob(const_cast<float*>(images + i * 3 * 224 * 224),
                                      {1, 3, 224, 224}, at::TensorOptions().dtype(at::kFloat))
                            .to(device)
                            .contiguous(at::MemoryFormat::ChannelsLast);
                    ++vision_executions;
                    auto value = vision.forward({image}).toTensor();
                    if (value.sizes() != at::IntArrayRef({1, 256, 2048}) ||
                        value.scalar_type() != at::kBFloat16)
                        throw std::runtime_error("PI0.5 vision output contract differs");
                    if (use_gpu_prefix_assembly) {
                        prefix_input.narrow(1, i * 256, 256).copy_(value);
                        if (i == 2 && use_masked_image_cache && !third_image_cached)
                            cached_third_device.copy_(value);
                    } else {
                        auto host = value.contiguous().to(at::kCPU);
                        const auto* data = static_cast<const U16*>(host.const_data_ptr());
                        std::memcpy(embeddings.data() + i * 256 * 2048, data,
                                    256 * 2048 * sizeof(U16));
                        if (i == 2 && use_masked_image_cache && !third_image_cached)
                            cached_third_host.assign(data, data + 256 * 2048);
                    }
                    if (i == 2 && use_masked_image_cache && !third_image_cached) {
                        cached_third_image.assign(third_image, third_image + kImageElements);
                        third_image_cached = true;
                    }
                }
            if (use_gpu_prefix_assembly) {
                upload(token_ids_device, effective_tokens, at::kInt);
                if constexpr (kPhysicalTextTokens < kTextTokens) {
                    // The existing embedding ABI always writes 200 rows. Keep that
                    // scratch allocation and copy only the admitted physical capacity.
                    enqueue(pi05_text_embedding_run_device, text, token_ids_device.data_ptr(),
                            compact_text_device.data_ptr());
                    prefix_input.narrow(1, kTextOffset, kPhysicalTextTokens)
                        .copy_(compact_text_device.narrow(1, 0, kPhysicalTextTokens));
                } else {
                    enqueue(pi05_text_embedding_run_device, text, token_ids_device.data_ptr(),
                            prefix_input.narrow(1, kTextOffset, kPhysicalTextTokens).data_ptr());
                }
            } else {
                if constexpr (kPhysicalTextTokens < kTextTokens) {
                    check(pi05_text_embedding_run, text->handle, effective_tokens,
                          compact_text_host.data());
                    std::copy_n(compact_text_host.data(), kPhysicalTextTokens * 2048,
                                embeddings.data() + kTextOffset * 2048);
                } else
                    check(pi05_text_embedding_run, text->handle, effective_tokens,
                          embeddings.data() + kTextOffset * 2048);
            }
            if (!use_gpu_prefix_assembly)
                upload(prefix_input, embeddings.data(), at::kBFloat16);
            if (!use_mask_layout_cache || !mask_layout_cached ||
                !std::equal(cached_token_mask.begin(), cached_token_mask.end(), token_mask))
                prepare_layout(token_mask);
            else
                ++mask_layout_hits;
            if (use_prefix_graph) {
                if (!prefix_graph) {
                    for (int i = 0; i < 3; ++i)
                        prefix_layers();
                    stream.synchronize();
                    auto pending = std::make_unique<at::cuda::CUDAGraph>();
                    capture_transition([&] { pending->capture_begin(); });
                    try {
                        prefix_layers();
                    } catch (...) {
                        auto original = std::current_exception();
                        capture_transition([&] { pending->capture_end(); });
                        std::rethrow_exception(original);
                    }
                    capture_transition([&] { pending->capture_end(); });
                    prefix_graph = std::move(pending);
                }
                prefix_graph->replay();
            } else
                prefix_layers();
            for (int i = 0; i < 18; ++i)
                enqueue(pi05_expert_attention_update_prefix_device, expert[i].attention,
                        pb[i].cache_k.data_ptr(), pb[i].cache_v.data_ptr(), expert_mask.data_ptr());
            upload(initial, noise, at::kFloat);
            if (!graph) {
                for (int i = 0; i < 3; ++i)
                    steps();
                stream.synchronize();
                auto pending = std::make_unique<at::cuda::CUDAGraph>();
                capture_transition([&] { pending->capture_begin(); });
                try {
                    if (diagnostic_capture_failure) {
                        if (diagnostic_capture_failure == 2) {
                            // Diagnostic only: synchronization is prohibited during capture.
                            // Invalidate it to exercise the process-fatal end-capture path.
                            (void)cudaStreamSynchronize(stream.stream());
                        }
                        throw std::runtime_error("Injected PI0.5 capture-body failure");
                    }
                    result = steps();
                } catch (...) {
                    // Match torch.cuda.graph's exception exit: end capture before any
                    // synchronization or pool destruction. This model stays poisoned.
                    auto original = std::current_exception();
                    capture_transition([&] { pending->capture_end(); });
                    std::rethrow_exception(original);
                }
                capture_transition([&] { pending->capture_end(); });
                graph = std::move(pending);
            }
            graph->replay();
            stream.synchronize();
            auto host = result.to(at::kCPU);
            std::memcpy(output, host.const_data_ptr(), 320 * sizeof(float));
            has_successful_forward = true;
        } catch (...) {
            poisoned = true;
            try {
                stream.synchronize();
            } catch (...) {
            }
            throw;
        }
    }
};

template <typename F> int boundary(F fn) noexcept {
    try {
        error_text[0] = '\0';
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error_text, sizeof(error_text), "%s", e.what());
    } catch (...) {
        std::snprintf(error_text, sizeof(error_text), "Unknown PI0.5 model exception");
    }
    return -1;
}
} // namespace

extern "C" const char* pi05_model_last_error() {
    return error_text;
}
extern "C" int pi05_model_prefix_tokens() {
    return kPrefixTokens;
}
extern "C" int pi05_model_max_valid_text_tokens() {
    return kPhysicalTextTokens;
}
extern "C" int pi05_model_image_lut(void* handle, float* output, size_t elements) {
    return boundary([&] {
        if (!handle || !output || elements != 256)
            throw std::invalid_argument("Invalid PI0.5 image LUT request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned)
            throw std::runtime_error("PI0.5 image LUT thread/poisoned-state violation");
        std::copy(model->image_lut.begin(), model->image_lut.end(), output);
    });
}
extern "C" int pi05_model_sample_noise(void* handle, float* output, size_t elements) {
    return boundary([&] {
        if (!handle || !output || elements != 320)
            throw std::invalid_argument("Invalid PI0.5 noise request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned)
            throw std::runtime_error("PI0.5 noise thread/poisoned-state violation");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard stream_guard(model->stream);
        auto noise = at::normal(0.0, 1.0, {1, 10, 32}, std::nullopt,
                                at::TensorOptions().device(model->device).dtype(at::kFloat))
                         .to(at::kCPU);
        std::memcpy(output, noise.const_data_ptr(), 320 * sizeof(float));
    });
}
static void verify_cuda_target(int device) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess)
        throw std::runtime_error("Cannot inspect PI0.5 GPU target");
    if (properties.major != PI05_CUDA_ARCH_MAJOR || properties.minor != PI05_CUDA_ARCH_MINOR)
        throw std::invalid_argument(
            "This PI0.5 native bundle requires its compiled CUDA architecture");
    // Product binding is part of the fresh Hopper contract. Historical SM89
    // bundles remain capability-bound, as they were before this port.
    if (PI05_CUDA_ARCH_MAJOR >= 9 && std::strstr(properties.name, PI05_CUDA_PRODUCT) == nullptr)
        throw std::invalid_argument("This PI0.5 native bundle requires its compiled GPU product");
}
extern "C" int pi05_model_create(const char* artifact, int device, const Pi05Bf16Weight* weights,
                                 size_t count, void** handle) {
    if (handle)
        *handle = nullptr;
    return boundary([&] {
        if (!artifact || !handle || device < 0 || device > 127)
            throw std::invalid_argument("Invalid PI0.5 model creation arguments");
        if (!weights || count != 811)
            throw std::invalid_argument("Expected 811 PI0.5 legacy inference tensors");
        std::vector<Pi05Weight> mixed(count);
        for (size_t i = 0; i < count; ++i)
            mixed[i] = {weights[i].name,  weights[i].data, weights[i].elements,
                        weights[i].shape, weights[i].rank, PI05_WEIGHT_BF16};
        c10::cuda::CUDAGuard guard(device);
        c10::InferenceMode inference;
        verify_cuda_target(device);
        *handle = new Model(artifact, device, mixed.data(), mixed.size(),
                            Sampling{PI05_SAMPLING_LEGACY_EULER_T10, 10, 0.0f, 0.0f});
    });
}
extern "C" int pi05_model_create_configured(const char* artifact, int device,
                                            const Pi05Weight* weights, size_t count,
                                            const Pi05SamplingConfig* config, void** handle) {
    if (handle)
        *handle = nullptr;
    return boundary([&] {
        if (!artifact || !handle || !weights || !config || device < 0 || device > 127)
            throw std::invalid_argument("Invalid configured PI0.5 model creation arguments");
        const Sampling sampling = parse_sampling(*config);
        c10::cuda::CUDAGuard guard(device);
        c10::InferenceMode inference;
        verify_cuda_target(device);
        *handle = new Model(artifact, device, weights, count, sampling);
    });
}
extern "C" int pi05_model_forward(void* handle, const float* images, size_t image_elements,
                                  const int32_t* tokens, const uint8_t* mask, size_t token_count,
                                  const float* noise, size_t noise_elements, float* output,
                                  size_t output_elements) {
    return boundary([&] {
        if (!handle || !images || !tokens || !mask || !noise || !output ||
            image_elements != 3 * 3 * 224 * 224 || token_count != 200 || noise_elements != 320 ||
            output_elements != 320)
            throw std::invalid_argument("PI0.5 prepared input dimensions differ");
        for (size_t i = 0; i < image_elements; ++i)
            if (!std::isfinite(images[i]))
                throw std::invalid_argument("Nonfinite image input");
        for (int i = 0; i < 200; ++i)
            if (tokens[i] < 0 || tokens[i] >= 257152 || mask[i] > 1)
                throw std::invalid_argument("PI0.5 tokens/mask differ");
        if (std::count(mask, mask + 200, uint8_t{1}) > kPhysicalTextTokens)
            throw std::invalid_argument(
                "PI0.5 request exceeds this bundle's maximum valid text tokens");
        for (int i = 0; i < 320; ++i)
            if (!std::isfinite(noise[i]))
                throw std::invalid_argument("Nonfinite noise input");
        static_cast<Model*>(handle)->forward(images, tokens, mask, noise, output);
    });
}
extern "C" int pi05_model_destroy(void* handle) {
    return boundary([&] {
        if (!handle)
            return;
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id())
            throw std::runtime_error("PI0.5 destruction thread differs");
        c10::cuda::CUDAGuard guard(model->device);
        delete model;
    });
}

// Not exposed by the service or normal Rust API. Used only by the test feature.
extern "C" int pi05_model_diagnostic_capture_failure(void* handle, int mode) {
    return boundary([&] {
        if (!handle || (mode != 1 && mode != 2))
            throw std::invalid_argument("Invalid capture diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned)
            throw std::runtime_error("Capture diagnostic requires a fresh owning model");
        model->diagnostic_capture_failure = mode;
    });
}

// Test-only A/B control. Each choice must be made on a fresh model because the
// selected CPU path is fixed into the first captured CUDA graph.
extern "C" int pi05_model_diagnostic_invariant_cache(void* handle, int enabled) {
    return boundary([&] {
        if (!handle || (enabled != 0 && enabled != 1))
            throw std::invalid_argument("Invalid invariant-cache diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned)
            throw std::runtime_error("Invariant-cache diagnostic requires a fresh owning model");
        model->use_invariant_cache = enabled != 0;
    });
}

extern "C" int pi05_model_diagnostic_masked_image_cache(void* handle, int enabled) {
    return boundary([&] {
        if (!handle || (enabled != 0 && enabled != 1))
            throw std::invalid_argument("Invalid masked-image-cache diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned)
            throw std::runtime_error("Masked-image-cache diagnostic requires a fresh owning model");
        model->use_masked_image_cache = enabled != 0;
    });
}

extern "C" int pi05_model_diagnostic_gpu_prefix_assembly(void* handle, int enabled) {
    return boundary([&] {
        if (!handle || (enabled != 0 && enabled != 1))
            throw std::invalid_argument("Invalid GPU-prefix diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned)
            throw std::runtime_error("GPU-prefix diagnostic requires a fresh owning model");
        if (!enabled && model->vision_trt)
            throw std::invalid_argument("TRT vision requires GPU prefix assembly");
        model->use_gpu_prefix_assembly = enabled != 0;
    });
}

extern "C" int pi05_model_diagnostic_vision_trt(void* handle, const char* helper,
                                                const char* engine) {
    return boundary([&] {
        if (!handle || !helper || !helper[0] || !engine || !engine[0])
            throw std::invalid_argument("Invalid PI0.5 TRT vision diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned || model->vision_trt || model->has_successful_forward)
            throw std::runtime_error("TRT vision diagnostic requires a fresh owning model");
        if ((kPhysicalImageViews != 2 && PI05_CUDA_ARCH_MAJOR != 11) ||
            !model->use_gpu_prefix_assembly)
            throw std::invalid_argument("TRT vision requires two-view geometry and GPU assembly");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard stream_guard(model->stream);
        auto backend = std::make_unique<VisionTrt>(helper, engine, model->gpu);
        auto input =
            at::empty({2, 3, 224, 224}, at::TensorOptions().device(model->device).dtype(at::kHalf));
        auto output =
            at::empty({2, 256, 2048}, at::TensorOptions().device(model->device).dtype(at::kHalf));
        model->vision_trt_input = std::move(input);
        model->vision_trt_output = std::move(output);
        model->vision_trt = std::move(backend);
        model->vision = torch::jit::Module();
    });
}

extern "C" int pi05_model_diagnostic_prefix_trt(void* handle, const char* helper,
                                                const char* engine_dir, std::uint32_t layer_mask) {
    return boundary([&] {
        if (!handle || !helper || !helper[0] || !engine_dir || !engine_dir[0] || !layer_mask ||
            (layer_mask >> 17))
            throw std::invalid_argument("Invalid PI0.5 prefix TRT diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned || model->has_successful_forward)
            throw std::runtime_error("Prefix TRT diagnostic requires a fresh owning model");
        for (const auto& backend : model->prefix_trt)
            if (backend)
                throw std::runtime_error("Prefix TRT diagnostic already configured");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard stream_guard(model->stream);
        std::array<std::unique_ptr<PrefixTrt>, 17> backends;
        std::array<Tensor, 17> outputs;
        for (int i = 0; i < 17; ++i) {
            if (!(layer_mask & (1u << i)))
                continue;
            char name[32];
            std::snprintf(name, sizeof(name), "/layer_%02d.engine", i);
            std::string path = std::string(engine_dir) + name;
            backends[i] = std::make_unique<PrefixTrt>(helper, path.c_str(), model->gpu);
            outputs[i] = model->bf({1, kPrefixTokens, 2048});
        }
        model->prefix_trt = std::move(backends);
        model->prefix_trt_output = std::move(outputs);
    });
}

extern "C" int pi05_model_configure_vision_trt(void* handle, const char* helper,
                                               const char* engine) {
    return pi05_model_diagnostic_vision_trt(handle, helper, engine);
}
extern "C" int pi05_model_configure_prefix_trt(void* handle, const char* helper,
                                               const char* engine_dir, std::uint32_t layer_mask) {
    return pi05_model_diagnostic_prefix_trt(handle, helper, engine_dir, layer_mask);
}

extern "C" int pi05_model_diagnostic_vision_counts(void* handle, std::uint64_t* output,
                                                   size_t elements) {
    return boundary([&] {
        if (!handle || !output || elements != 3)
            throw std::invalid_argument("Invalid PI0.5 diagnostic vision-count request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned)
            throw std::runtime_error(
                "PI0.5 diagnostic vision-count thread/poisoned-state violation");
        output[0] = model->vision_executions;
        output[1] = model->masked_image_cache_hits;
        output[2] = model->changed_third_fallbacks;
    });
}

extern "C" int pi05_model_diagnostic_prefix_mlp(void* handle, size_t layer,
                                                std::uint16_t* mlp_input, size_t mlp_input_elements,
                                                std::uint16_t* down_input,
                                                size_t down_input_elements,
                                                std::uint16_t* mlp_output,
                                                size_t mlp_output_elements, size_t* prefix_tokens) {
    return boundary([&] {
        const size_t expected_input = static_cast<size_t>(kPrefixTokens) * 2048;
        const size_t expected_down = static_cast<size_t>(kPrefixTokens) * 16384;
        if (!handle || layer >= 17 || !mlp_input || !down_input || !mlp_output || !prefix_tokens ||
            mlp_input_elements != expected_input || down_input_elements != expected_down ||
            mlp_output_elements != expected_input)
            throw std::invalid_argument("Invalid PI0.5 prefix MLP diagnostic request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned)
            throw std::runtime_error("PI0.5 prefix MLP diagnostic thread/poisoned-state violation");
        if (!model->has_successful_forward)
            throw std::runtime_error("PI0.5 prefix MLP diagnostic requires a successful forward");
        if (model->prefix_trt[layer])
            throw std::runtime_error(
                "Native MLP boundary readback is unavailable for a TensorRT-replaced layer");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        model->stream.synchronize();
        auto status = cudaMemcpy(mlp_input, model->pb[layer].post.const_data_ptr(),
                                 expected_input * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("PI0.5 prefix MLP input readback: ") +
                                     cudaGetErrorString(status));
        char error[2048] = {};
        if (pi05_prefix_mlp_diagnostic_copy(model->prefix[layer].mlp->handle, down_input,
                                            down_input_elements, mlp_output, mlp_output_elements,
                                            error, sizeof(error)))
            throw std::runtime_error(std::string("PI0.5 prefix MLP readback: ") + error);
        *prefix_tokens = kPrefixTokens;
    });
}

extern "C" int pi05_model_diagnostic_prefix_finite(void* handle, std::uint64_t* output,
                                                   size_t elements) {
    return boundary([&] {
        if (!handle || !output || elements != 2)
            throw std::invalid_argument("Invalid PI0.5 prefix finiteness diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned ||
            !model->has_successful_forward)
            throw std::runtime_error("Prefix finiteness requires a successful owning model");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard stream_guard(model->stream);
        output[0] = 0;
        output[1] = 0;
        auto inspect = [&](const Tensor& value, const std::string& name) {
            if (!at::isfinite(value).all().item<bool>())
                throw std::runtime_error("Nonfinite PI0.5 physical prefix tensor: " + name);
            ++output[0];
            output[1] += value.numel();
        };
        inspect(model->prefix_input, "input");
        for (size_t i = 0; i < model->pb.size(); ++i) {
            const auto& b = model->pb[i];
            const auto tag = std::to_string(i) + ".";
            inspect(b.norm, tag + "norm");
            inspect(b.q, tag + "q");
            inspect(b.k, tag + "k");
            inspect(b.v, tag + "v");
            inspect(b.rotated, tag + "rotated");
            inspect(b.cache_k, tag + "cache_k");
            inspect(b.cache_v, tag + "cache_v");
            // The last layer intentionally computes KV only; its later buffers
            // have never been initialized and must not be inspected.
            if (i == 17)
                continue;
            inspect(b.context, tag + "context");
            inspect(b.residual, tag + "residual");
            inspect(b.post, tag + "post");
            inspect(b.next, tag + "next");
        }
    });
}

extern "C" int pi05_model_diagnostic_expert_attention(
    void* handle, size_t layer, void* rotated_q, size_t q_elements, void* suffix_k,
    size_t k_elements, void* suffix_v, size_t v_elements, void* prefix_k, size_t pk_elements,
    void* prefix_v, size_t pv_elements, float* mask, size_t mask_elements, void* context,
    size_t context_elements) {
    return boundary([&] {
        constexpr size_t q_count = 10 * 2048, suffix_count = 10 * 256;
        constexpr size_t prefix_count = static_cast<size_t>(kPrefixTokens) * 256;
        constexpr size_t mask_count = 10 * static_cast<size_t>(kExpertKvTokens);
        if (!handle || layer >= 18 || !rotated_q || !suffix_k || !suffix_v || !prefix_k ||
            !prefix_v || !mask || !context || q_elements != q_count ||
            context_elements != q_count || k_elements != suffix_count ||
            v_elements != suffix_count || pk_elements != prefix_count ||
            pv_elements != prefix_count || mask_elements != mask_count)
            throw std::invalid_argument("Invalid PI0.5 expert attention diagnostic request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned ||
            !model->has_successful_forward)
            throw std::runtime_error("Expert attention capture requires a successful owning model");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        model->stream.synchronize();
        const auto& e = model->eb[layer];
        const auto& p = model->pb[layer];
        auto copy = [&](void* destination, const Tensor& value, size_t bytes) {
            if (static_cast<size_t>(value.nbytes()) != bytes)
                throw std::runtime_error("PI0.5 expert attention capture tensor size differs");
            const auto status =
                cudaMemcpy(destination, value.const_data_ptr(), bytes, cudaMemcpyDeviceToHost);
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("PI0.5 expert attention readback: ") +
                                         cudaGetErrorString(status));
        };
        // Expert buffers are reused for every NFE; after forward these contain
        // the final step, not the first-step boundary or a time-averaged tensor.
        copy(rotated_q, e.rotated_q, q_count * sizeof(std::uint16_t));
        copy(suffix_k, e.rotated_k, suffix_count * sizeof(std::uint16_t));
        copy(suffix_v, e.v, suffix_count * sizeof(std::uint16_t));
        copy(prefix_k, p.cache_k, prefix_count * sizeof(std::uint16_t));
        copy(prefix_v, p.cache_v, prefix_count * sizeof(std::uint16_t));
        copy(mask, model->expert_mask, mask_count * sizeof(float));
        copy(context, e.context, q_count * sizeof(std::uint16_t));
    });
}

extern "C" int pi05_model_diagnostic_expert_adarms(void* handle, size_t index, void* input,
                                                   size_t input_elements, void* output,
                                                   size_t output_elements, void* gate,
                                                   size_t gate_elements) {
    return boundary([&] {
        constexpr size_t tensor_count = 10 * 1024, gate_count = 1024;
        if (!handle || index >= 37 || !input || !output || !gate ||
            input_elements != tensor_count || output_elements != tensor_count ||
            gate_elements != gate_count)
            throw std::invalid_argument("Invalid PI0.5 expert AdaRMS diagnostic request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned ||
            !model->has_successful_forward)
            throw std::runtime_error("Expert AdaRMS capture requires a successful owning model");
        if (!model->sampling.snapflow() || model->sampling.steps != 1)
            throw std::runtime_error("Expert AdaRMS capture requires the SnapFlow N1 contract");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        model->stream.synchronize();
        const Tensor* captured_input = nullptr;
        const Tensor* captured_output = nullptr;
        const Tensor* captured_gate = nullptr;
        if (index == 36) {
            captured_input = &model->hidden.back();
            captured_output = &model->normalized;
            captured_gate = &model->gate;
        } else {
            const size_t layer = index / 2;
            const bool post = (index % 2) != 0;
            const auto& b = model->eb[layer];
            captured_input = post ? &b.residual : &model->hidden[layer];
            captured_output = post ? &b.post : &b.norm;
            captured_gate = post ? &b.post_gate : &b.gate;
        }
        auto copy = [&](void* destination, const Tensor& value, size_t count, const char* name) {
            if (value.scalar_type() != at::kBFloat16 || static_cast<size_t>(value.numel()) != count)
                throw std::runtime_error(std::string("PI0.5 expert AdaRMS tensor mismatch: ") +
                                         name);
            const auto status = cudaMemcpy(destination, value.const_data_ptr(),
                                           count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("PI0.5 expert AdaRMS readback: ") + name +
                                         ": " + cudaGetErrorString(status));
        };
        copy(input, *captured_input, tensor_count, "input");
        copy(output, *captured_output, tensor_count, "output");
        copy(gate, *captured_gate, gate_count, "gate");
    });
}

extern "C" int pi05_model_diagnostic_snapflow(void* handle, float* current_condition,
                                              size_t current_elements, float* target_output,
                                              size_t target_elements, float* combined_condition,
                                              size_t combined_elements, float* modulations,
                                              size_t modulation_elements, float* preclamp_velocity,
                                              size_t velocity_elements) {
    return boundary([&] {
        constexpr size_t condition_count = 1024;
        constexpr size_t modulation_count = 37 * 3072;
        constexpr size_t velocity_count = 10 * 32;
        if (!handle || !current_condition || !target_output || !combined_condition ||
            !modulations || !preclamp_velocity || current_elements != condition_count ||
            target_elements != condition_count || combined_elements != condition_count ||
            modulation_elements != modulation_count || velocity_elements != velocity_count)
            throw std::invalid_argument("Invalid PI0.5 SnapFlow diagnostic request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned ||
            !model->has_successful_forward)
            throw std::runtime_error("SnapFlow diagnostic requires a successful owning model");
        if (!model->sampling.snapflow() || model->sampling.steps != 1)
            throw std::runtime_error("SnapFlow diagnostic requires the SnapFlow N1 contract");
        c10::cuda::CUDAGuard guard(model->device);
        c10::InferenceMode inference;
        c10::cuda::CUDAStreamGuard stream_guard(model->stream);
        // Recompute only the current-time branch into temporary storage. The
        // trained target, combined cache, modulation cache, and velocity remain
        // read-only. This uses the same stage and t=1 embedding as construction.
        auto current = model->fp({1, 1024});
        model->enqueue(pi05_conditioning_prepare_device, model->conditioning,
                       model->times[0].data_ptr(), current.data_ptr());
        model->stream.synchronize();
        auto copy = [&](float* destination, const Tensor& value, size_t count, const char* name) {
            if (static_cast<size_t>(value.numel()) != count || value.scalar_type() != at::kFloat)
                throw std::runtime_error(
                    std::string("PI0.5 SnapFlow diagnostic tensor mismatch: ") + name);
            const auto status = cudaMemcpy(destination, value.const_data_ptr(),
                                           count * sizeof(float), cudaMemcpyDeviceToHost);
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("PI0.5 SnapFlow diagnostic readback: ") +
                                         name + ": " + cudaGetErrorString(status));
        };
        copy(current_condition, current, condition_count, "current");
        copy(target_output, model->target_condition, condition_count, "target");
        copy(combined_condition, model->cached_conditions[0], condition_count, "combined");
        copy(modulations, model->cached_modulations[0], modulation_count, "modulations");
        copy(preclamp_velocity, model->velocity, velocity_count, "preclamp velocity");
    });
}

extern "C" int pi05_model_diagnostic_prefix_graph(void* handle, int enabled) {
    return boundary([&] {
        if (!handle || (enabled != 0 && enabled != 1))
            throw std::invalid_argument("Invalid prefix-graph diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned)
            throw std::runtime_error("Prefix-graph diagnostic requires a fresh owning model");
        model->use_prefix_graph = enabled != 0;
    });
}

extern "C" int pi05_model_diagnostic_mask_layout_cache(void* handle, int enabled) {
    return boundary([&] {
        if (!handle || (enabled != 0 && enabled != 1))
            throw std::invalid_argument("Invalid mask-layout cache diagnostic");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned)
            throw std::runtime_error("Mask-layout cache diagnostic requires a fresh owning model");
        model->use_mask_layout_cache = enabled != 0;
    });
}
extern "C" int pi05_model_diagnostic_layout_counts(void* handle, std::uint64_t* output,
                                                   size_t elements) {
    return boundary([&] {
        if (!handle || !output || elements != 2)
            throw std::invalid_argument("Invalid mask-layout count request");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->poisoned)
            throw std::runtime_error("Mask-layout count thread/poisoned-state violation");
        output[0] = model->mask_layout_preparations;
        output[1] = model->mask_layout_hits;
    });
}

// Additive Thor ABI, invoked before the first warmup/capture.
extern "C" int pi05_model_configure_thor_scales(void* handle, const float* scales, size_t count) {
    return boundary([&] {
        if (!handle || !scales || count != 34 || PI05_CUDA_ARCH_MAJOR != 11 || kPrefixTokens != 968)
            throw std::invalid_argument("Invalid PI0.5 Thor NVFP4 calibration");
        auto* model = static_cast<Model*>(handle);
        if (model->owner != std::this_thread::get_id() || model->graph || model->prefix_graph ||
            model->poisoned || model->has_successful_forward || !model->vision_trt)
            throw std::runtime_error("Thor calibration requires a fresh owning TensorRT model");
        for (size_t i = 0; i < count; ++i)
            if (!std::isfinite(scales[i]) || scales[i] <= 0)
                throw std::invalid_argument("Thor calibration requires positive finite ranges");
#if defined(PI05_THOR_MIXED_MODEL)
        c10::cuda::CUDAGuard guard(model->device);
        for (int i = 0; i < 17; ++i) {
            std::array<float, 2> values{scales[2 * i], scales[2 * i + 1]};
            check(pi05_prefix_mlp_quantization_scales, model->prefix[i].mlp->handle, values.data(),
                  1);
        }
#else
        throw std::runtime_error("Model was built without Thor runtime support");
#endif
    });
}
